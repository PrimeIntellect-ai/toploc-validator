"""Web server module for the TopLoc Validator package."""

from fastapi import FastAPI, HTTPException, Depends, Security
import asyncio
import random
import logging
from pydantic import BaseModel
import argparse
from contextlib import asynccontextmanager
import shutil
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from typing import Annotated
import subprocess
from pathlib import Path
import requests
import socket

from toplocvalidator import env
from toplocvalidator.shardcast_downloader import run_main_bg
from toplocvalidator.validation_server import (
    ValidationStateManager,
    ValidationStatus,
    ValidationState,
)
from toplocvalidator.batch_processing.validation_engine import ValidationEngine
from toplocvalidator.validation_flow import (
    process_file,
    process_group_files,
)
from toplocvalidator.file_retrieval.gcp import GcpBucket
from toplocvalidator.file_processing import set_topk
from toplocvalidator.datamodels import GroupValidationRequest
from toplocvalidator.distributed_validation import DistributedValidationManager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

server_state = ValidationStateManager()
validation_engine = None
distributed_manager: DistributedValidationManager | None = None

gcp_bucket: GcpBucket | None = None


def initialize_gcp_bucket(gcp_path: str) -> None:
    """Initialize the GCP bucket with the given path."""
    global gcp_bucket
    if env.GCP_CREDENTIALS == "":
        raise RuntimeError(
            "GCP credentials not set. Please set the GCP_CREDENTIALS environment variable."
        )
    gcp_bucket = GcpBucket(gcp_path=gcp_path, credentials_base64=env.GCP_CREDENTIALS)


def get_host_info() -> tuple[str, str]:
    hostname: str = socket.gethostname()
    ip_address: str = socket.gethostbyname(hostname)
    return hostname, ip_address


hostname, ip = get_host_info()
print(f"Hostname: {hostname}")
print(f"IP Address: {ip}")

# Add security scheme
security = HTTPBearer()


# Add authentication dependency
async def verify_token(
    credentials: Annotated[HTTPAuthorizationCredentials, Security(security)],
) -> str:
    """
    Verify the authentication token.

    Parameters:
    - credentials (HTTPAuthorizationCredentials): The credentials containing the bearer token

    Returns:
    - str: The verified token

    Raises:
    - HTTPException: If the token is invalid
    """
    if env.TOPLOCVALIDATOR_AUTH_TOKEN == "":
        return credentials.credentials
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized. Please provide a valid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if credentials.credentials != env.TOPLOCVALIDATOR_AUTH_TOKEN:
        raise HTTPException(
            status_code=403,
            detail="Forbidden. The authentication token is incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup
    env.TMP_DIR.mkdir(parents=True, exist_ok=True)
    if env.SHARDCAST_SERVERS:
        shardcast_process = run_main_bg(
            servers=env.SHARDCAST_SERVERS,
            output_dir=env.SHARDCAST_OUTPUT_DIR,
            versions_to_keep=env.SHARDCAST_VERSIONS_TO_KEEP,
            backlog_version=env.SHARDCAST_BACKLOG_VERSION,
        )
    else:
        shardcast_process = None

    # Initialize distributed validation manager if enabled
    global distributed_manager
    if env.ENABLE_DISTRIBUTED and env.WORKER_URLS:
        logger.info(
            f"Initializing distributed validation with workers: {env.WORKER_URLS}"
        )
        distributed_manager = DistributedValidationManager(env.WORKER_URLS)
        await distributed_manager.start()
    else:
        distributed_manager = None

    yield
    # Shutdown
    if distributed_manager:
        logger.info("Stopping distributed validation manager")
        await distributed_manager.stop()

    logger.info(f"Cleaning up temporary directory: {env.TMP_DIR}")
    try:
        if env.TMP_DIR.exists():
            shutil.rmtree(env.TMP_DIR)
            logger.info("Temporary directory cleaned up successfully")
    except Exception as e:
        logger.error(f"Error cleaning up temporary directory: {e}")
    if shardcast_process:
        import os
        import signal

        # SIGTERM is not working, so we use SIGKILL
        if shardcast_process.pid:
            os.kill(shardcast_process.pid, signal.SIGKILL)
        shardcast_process.join()


app = FastAPI(lifespan=lifespan)


async def debug_validate_file(filepath: str, sha: str) -> ValidationStatus:
    """
    Simulate file validation process.
    In a real implementation, you would add your actual validation logic here.
    """
    # Get validation time from app state
    validation_time = app.state.debug_validation_time
    logger.info(f"{filepath=} {sha=} {validation_time=}")

    # Simulate some processing time
    await asyncio.sleep(validation_time)

    # Simulate validation result (random for demonstration)
    return (
        ValidationStatus.ACCEPTED
        if random.random() > 0.5
        else ValidationStatus.REJECTED
    )


leaky_bucket_lock = asyncio.Lock()
leaky_bucket_dict = {}


async def process_validation(filepath: str, sha: str, node_address: str) -> None:
    await server_state.start_validation(filepath)
    try:
        # Use debug validation if debug time is set, otherwise use real validation
        if hasattr(app.state, "debug_validation_time"):
            result = await debug_validate_file(filepath, sha)
            state = ValidationState(status=result, reason="Debug validation")
        elif env.ENABLE_DISTRIBUTED and distributed_manager:
            # Use distributed validation
            state = await distributed_manager.validate_file(filepath, sha, node_address)
            result = state.status
        else:
            # Use local validation
            if not validation_engine or not gcp_bucket:
                raise RuntimeError("Validation engine or GCP bucket not initialized")
            state = await process_file(
                engine=validation_engine,
                gcp_bucket=gcp_bucket,
                filepath=filepath,
                sha=sha,
            )
            result = state.status
        try:
            await leaky_bucket_lock.acquire()
            if result == ValidationStatus.ACCEPTED:
                leaky_bucket_dict[node_address] = max(
                    leaky_bucket_dict.get(node_address, 0) - 0.1, 0
                )
                if gcp_bucket:
                    gcp_bucket.set_accepted_flag(filepath, state.sample_count)
            elif result == ValidationStatus.MISSING:
                result = ValidationStatus.CRASHED  # TODO: This is for BC reasons
            else:
                logger.info(
                    f"Leaky bucket: {node_address} has been rejected for {filepath}, incrementing leaky bucket"
                )
                leaky_bucket_dict[node_address] = (
                    leaky_bucket_dict.get(node_address, 0) + 1
                )

            # If below leaky const, we accept but dont set the accepted flag
            if leaky_bucket_dict[node_address] < env.TOPLOC_LEAKY_CONST:
                result = ValidationStatus.ACCEPTED

            logger.info(f"Leaky bucket counters: {leaky_bucket_dict}")
            await server_state.complete_validation(filepath, result)
        finally:
            leaky_bucket_lock.release()

    except Exception as e:
        # In case of error, make sure to release the current validation lock
        await server_state.complete_validation(filepath, ValidationStatus.CRASHED)
        logger.error(f"Error validating {filepath}: {e}")


async def process_group_validation(
    filepath: str,
    file_data: GroupValidationRequest,
) -> None:
    await server_state.start_validation(filepath)
    try:
        if hasattr(app.state, "debug_validation_time"):
            result = await debug_validate_file(filepath, ", ".join(file_data.file_shas))
            state = ValidationState(status=result, reason="Debug validation")
        elif env.ENABLE_DISTRIBUTED and distributed_manager:
            # Use distributed validation
            p_filepath = Path(filepath)
            filepaths = [
                str(p_filepath.with_name(f"{p_filepath.stem}-{i}{p_filepath.suffix}"))
                for i in range(file_data.group_size)
            ]
            state = await distributed_manager.validate_group(filepath, file_data)
        else:
            # Use local validation
            if not validation_engine or not gcp_bucket:
                raise RuntimeError("Validation engine or GCP bucket not initialized")
            p_filepath = Path(filepath)
            filepaths = [
                str(p_filepath.with_name(f"{p_filepath.stem}-{i}{p_filepath.suffix}"))
                for i in range(file_data.group_size)
            ]
            state = await process_group_files(
                engine=validation_engine,
                gcp_bucket=gcp_bucket,
                filepaths=filepaths,
                file_data=file_data,
            )

        if env.TOPLOC_DISCORD_WEBHOOK and state.status != ValidationStatus.ACCEPTED:
            txt = f"## [{state.status.value.upper()}] {validation_engine.model_name_or_path}\n{gcp_bucket.bucket_name}/{gcp_bucket.destination_folder}\n{filepath}\n\n"
            txt += f"**Host**\n{hostname} {ip}\n\n"
            txt += f"**Claims**\n{state.output_flops:,} flops {state.sample_count:,} samples\n\n"
            txt += f"**Reason**\n{state.reason}\n\n"
            txt += f"**Leaky bucket counter (Before)**\n{leaky_bucket_dict}"

            payload = {}
            if state.reason:
                payload["embeds"] = [{"description": txt}]
            requests.post(env.TOPLOC_DISCORD_WEBHOOK, json=payload)
        # Apply leaky bucket logic
        try:
            await leaky_bucket_lock.acquire()
            if state.status == ValidationStatus.ACCEPTED:
                leaky_bucket_dict[file_data.group_id] = max(
                    leaky_bucket_dict.get(file_data.group_id, 0) - 0.1, 0
                )
                # Set accepted flag for all files in the group
                for f in filepaths:
                    gcp_bucket.set_accepted_flag(f, state.sample_count)
            elif state.status == ValidationStatus.MISSING:
                state.status = ValidationStatus.CRASHED  # TODO: This is for BC reasons
            else:
                logger.info(
                    f"Leaky bucket: {file_data.group_id} has been rejected for {filepath}, incrementing leaky bucket"
                )
                leaky_bucket_dict[file_data.group_id] = (
                    leaky_bucket_dict.get(file_data.group_id, 0) + 1
                )

            # If below leaky const, we accept but dont set the accepted flag
            if leaky_bucket_dict[file_data.group_id] < env.TOPLOC_LEAKY_CONST:
                state.status = ValidationStatus.ACCEPTED

            logger.info(f"Leaky bucket counters: {leaky_bucket_dict}")
            await server_state.complete_validation(
                filepath,
                state.status,
                state.reason,
                state.failing_indices,
                state.input_flops,
                state.output_flops,
            )
        finally:
            leaky_bucket_lock.release()

    except Exception as e:
        await server_state.complete_validation(
            filepath, ValidationStatus.CRASHED, reason=str(e)
        )
        logger.error(f"Error validating {filepath}: {e}")


class ValidationRequest(BaseModel):
    file_sha: str
    address: str | None = None


@app.post("/validate/{filepath:path}", tags=["Single File Operations"])
async def validate_file(
    filepath: str,
    file_data: ValidationRequest,
    token: Annotated[str, Depends(verify_token)],
):
    """
    Start validation process for a file.

    Parameters:
    - filepath (str): Path to the file to validate
    - file_data (ValidationRequest): Request body containing file SHA
    """
    # Log the file SHA
    logger.info(
        f"Received validation request for {filepath} with SHA: {file_data.file_sha} Address: {file_data.address}"
    )

    # Check if the file has been processed before
    if not env.DISABLE_CACHING and await server_state.is_processed_before(filepath):
        if server_state.validation_states[filepath].status in [
            ValidationStatus.ACCEPTED,
            ValidationStatus.PENDING,
            ValidationStatus.REJECTED,
        ]:
            return {"message": f"File {filepath} has already been processed."}
        else:
            logger.info(
                f"File {filepath} has been seen but had status {server_state.validation_states[filepath].status.name}"
            )

    # Run validation in background without waiting for it to complete
    asyncio.create_task(
        process_validation(filepath, file_data.file_sha, file_data.address or "unknown")
    )

    return {"message": f"Validation started for {filepath}"}


@app.post("/invalidate/{filepath:path}", tags=["Single File Operations"])
async def invalidate_file(filepath: str, token: Annotated[str, Depends(verify_token)]):
    """
    Invalidate a previously validated file.

    Parameters:
    - filepath (str): Path to the file to invalidate
    """
    if await gcp_bucket.delete_accepted_flag(filepath):
        return {"message": f"Invalidated {filepath}"}
    else:
        return {"message": f"{filepath} wasn't accepted"}


@app.get("/status/{filepath:path}", tags=["Single File Operations"])
async def get_file_validation_status(
    filepath: str, token: Annotated[str, Depends(verify_token)]
):
    """
    Get the current validation status of a file.

    Parameters:
    - filepath (str): Path to the file to check
    """
    if filepath not in server_state.validation_states:
        raise HTTPException(status_code=404, detail="File not found")

    return {
        "status": server_state.validation_states[filepath].status.value,
        "is_current": server_state.validation_states[filepath].status
        == ValidationStatus.PENDING,
    }


class GroupValidationResponse(BaseModel):
    status: str
    reason: str
    failing_indices: list[int]
    input_flops: int
    output_flops: int


@app.get("/statusgroup/{filepath:path}", tags=["Group Operations"])
async def get_grouped_files_validation_status(
    filepath: str,
    token: Annotated[str, Depends(verify_token)],
) -> GroupValidationResponse:
    if filepath not in server_state.validation_states:
        raise HTTPException(status_code=404, detail="File not found")

    state = server_state.validation_states[filepath]
    return GroupValidationResponse(
        status=state.status.value,
        reason=state.reason,
        failing_indices=state.failing_indices,
        input_flops=state.input_flops,
        output_flops=state.output_flops,
    )


@app.get("/", tags=["Health Check"])
async def root(token: Annotated[str, Depends(verify_token)]):
    """
    Root endpoint to check if the server is running.
    """
    return "OK"


@app.get("/health", tags=["Health Check"])
async def health_check():
    """
    Health check endpoint that returns 200 when the validation engine model is loaded,
    otherwise returns 500 with a message to try again later.
    """
    global validation_engine

    # If we're in debug mode (no real validation), we're always ready
    if hasattr(app.state, "debug_validation_time"):
        return {"status": "healthy", "message": "Server is ready (debug mode)"}

    # Check if validation engine exists and model is loaded
    if validation_engine is None:
        raise HTTPException(
            status_code=425, detail="Model is being loaded, please try again later"
        )

    if not validation_engine.is_model_loaded():
        raise HTTPException(
            status_code=425, detail="Model is being loaded, please try again later"
        )

    return {"status": "healthy", "message": "Server is ready"}


@app.get("/workers", tags=["Health Check"])
async def get_workers_status(token: Annotated[str, Depends(verify_token)]):
    """
    Get the status of all worker servers when distributed mode is enabled.

    Returns:
        List of worker status information or error if distributed mode is not enabled
    """
    if not env.ENABLE_DISTRIBUTED or not distributed_manager:
        raise HTTPException(status_code=400, detail="Distributed mode is not enabled")

    return {
        "workers": distributed_manager.get_workers_status(),
        "distributed_enabled": True,
    }


class ValidationStatesDistribution(BaseModel):
    pending: int = 0
    accepted: int = 0
    rejected: int = 0
    crashed: int = 0
    missing: int = 0
    total: int = 0


@app.get(
    "/validation-states-distribution",
    response_model=ValidationStatesDistribution,
    tags=["Analytics"],
)
async def get_validation_states_distribution(
    token: Annotated[str, Depends(verify_token)],
) -> ValidationStatesDistribution:
    """
    Get the distribution of validation states across all processed files.

    Returns:
    - ValidationStatesDistribution: Object containing counts for each validation state
    """
    # Initialize counters
    distribution = {
        ValidationStatus.PENDING: 0,
        ValidationStatus.ACCEPTED: 0,
        ValidationStatus.REJECTED: 0,
        ValidationStatus.CRASHED: 0,
        ValidationStatus.MISSING: 0,
    }

    # Count states - This isnt thread safe but we dont care
    for state in server_state.validation_states.values():
        if state.status in distribution:
            distribution[state.status] += 1

    # Return the distribution
    return ValidationStatesDistribution(
        pending=distribution[ValidationStatus.PENDING],
        accepted=distribution[ValidationStatus.ACCEPTED],
        rejected=distribution[ValidationStatus.REJECTED],
        crashed=distribution[ValidationStatus.CRASHED],
        missing=distribution[ValidationStatus.MISSING],
        total=sum(distribution.values()),
    )


# Note: we still need filepath here because it might be in a directory
@app.post("/validategroup/{filepath:path}", tags=["Group Operations"])
async def validate_grouped_files(
    filepath: str,
    file_data: GroupValidationRequest,
    token: Annotated[str, Depends(verify_token)],
):
    """
    Validate a file as part of a group validation process.

    Parameters:
    - file_data (GroupValidationRequest): Request body containing file SHAs and file information

    Returns:
    - str: Message indicating the validation has started
    """
    # Log the request details
    logger.info(
        f"Received group validation request for {filepath} with "
        f"File SHAs: {file_data.file_shas}, "
        f"Group ID: {file_data.group_id}, "
        f"File Number: {file_data.file_number}, Group Size: {file_data.group_size}"
    )

    # Check if the file has been processed before
    if not env.DISABLE_CACHING and await server_state.is_processed_before(filepath):
        if server_state.validation_states[filepath].status in [
            ValidationStatus.ACCEPTED,
            ValidationStatus.PENDING,
        ]:
            return {"message": f"File {filepath} has already been processed."}
        else:
            logger.info(
                f"File {filepath} has been seen but had status {server_state.validation_states[filepath].status.name}"
            )

    # Validate input
    if len(file_data.file_shas) != file_data.group_size:
        raise HTTPException(
            status_code=400,
            detail=f"Group size {file_data.group_size} does not match the number of file SHAs {len(file_data.file_shas)}",
        )

    # Run validation in background without waiting for it to complete
    asyncio.create_task(
        process_group_validation(
            filepath,
            file_data,
        )
    )

    return {
        "message": f"Validation started for group {file_data.group_id} file {file_data.file_number} containing {file_data.group_size} members"
    }


def main():
    """Entry point for the CLI command."""
    parser = argparse.ArgumentParser(description="File Validation Server")
    parser.add_argument(
        "--debug-validation-time",
        type=float,
        default=None,
        help="Debug option: Set the validation sleep time in seconds. If not set, uses real validation.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on (default: 8000)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        help="Path to the model to use for validation (default: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)",
    )
    parser.add_argument(
        "--gcp-path",
        type=str,
        default="toploc-testing/run0",
        help="GCP bucket path for file storage (default: toploc-testing/run0)",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Path to custom validation config file (default: use built-in config)",
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=1,
        help="Tensor parallel size for the vllm engine (default: 1)",
    )
    parser.add_argument(
        "--proof-topk",
        type=int,
        default=128,
        help="Topk for loading the proofs from files (default: 128)",
    )

    args = parser.parse_args()

    set_topk(args.proof_topk)

    # Store model path in app state
    app.state.model_path = args.model_path
    app.state.tp = args.tp

    # Save checkpoint 0 weights in the background
    if env.USE_STEP_RELOAD:
        step_0_path = env.SHARDCAST_OUTPUT_DIR / "step_0"
        logger.info(
            f"Saving checkpoint 0 weights for {args.model_path} to {step_0_path / 'model.safetensors'} in the background"
        )
        step_0_path.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(
            [
                "python",
                "create_ckpt_0.py",
                "--model_path",
                args.model_path,
                "--save_path",
                step_0_path / "model.safetensors",
            ]
        )

    # Only store debug_validation_time if it was explicitly set
    if args.debug_validation_time is not None:
        app.state.debug_validation_time = args.debug_validation_time
    else:
        # Initialize GCP bucket
        initialize_gcp_bucket(args.gcp_path)
        # Initialize validation engine with model path and config
        global validation_engine
        validation_engine = ValidationEngine(
            args.model_path, tp=args.tp, config_path=args.config_path
        )

    # Print args table using rich
    from rich.table import Table
    from rich.console import Console

    console = Console()
    table = Table(title="Server Configuration")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")
    table.add_row(
        "Debug Validation Time",
        f"{args.debug_validation_time} seconds"
        if args.debug_validation_time
        else "Disabled",
    )
    table.add_row("Port", str(args.port))
    table.add_row("Model Path", args.model_path)
    table.add_row("TP", str(args.tp))
    table.add_row("GCP Path", args.gcp_path)
    table.add_row("Config Path", args.config_path)
    table.add_row("Proof Topk", str(args.proof_topk))
    table.add_row("Use Step Reload", str(env.USE_STEP_RELOAD))
    table.add_row("Toploc2 Enabled", str(not env.SKIP_TOPLOC2_CHECK))
    console.print(table)

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
