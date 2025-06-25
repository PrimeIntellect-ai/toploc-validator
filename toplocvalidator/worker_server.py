"""Worker server for distributed validation processing.

This server performs validation work without maintaining state.
It receives validation requests from the main coordinator server.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
from contextlib import asynccontextmanager
import shutil
from typing import Optional
from pathlib import Path

from toplocvalidator import env
from toplocvalidator.shardcast_downloader import run_main_bg
from toplocvalidator.validation_server import ValidationStatus
from toplocvalidator.batch_processing.validation_engine import ValidationEngine
from toplocvalidator.validation_flow import process_file, process_group_files
from toplocvalidator.file_retrieval.gcp import GcpBucket
from toplocvalidator.datamodels import GroupValidationRequest

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

validation_engine: Optional[ValidationEngine] = None
gcp_bucket: Optional[GcpBucket] = None


class WorkerValidationRequest(BaseModel):
    filepath: str
    file_sha: str
    node_address: Optional[str] = None


class WorkerGroupValidationRequest(BaseModel):
    filepath: str
    file_data: GroupValidationRequest


class WorkerValidationResponse(BaseModel):
    status: str
    reason: str = ""
    failing_indices: list[int] = []
    input_flops: int = 0
    output_flops: int = 0
    sample_count: int = 0


def initialize_gcp_bucket(gcp_path: str) -> None:
    """Initialize the GCP bucket with the given path."""
    global gcp_bucket
    if env.GCP_CREDENTIALS == "":
        raise RuntimeError(
            "GCP credentials not set. Please set the GCP_CREDENTIALS environment variable."
        )
    gcp_bucket = GcpBucket(gcp_path=gcp_path, credentials_base64=env.GCP_CREDENTIALS)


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

    yield
    # Shutdown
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

        if shardcast_process.pid:
            os.kill(shardcast_process.pid, signal.SIGKILL)
        shardcast_process.join()


app = FastAPI(lifespan=lifespan, title="TopLoc Worker Server")


@app.post("/worker/validate", response_model=WorkerValidationResponse)
async def validate_file(request: WorkerValidationRequest) -> WorkerValidationResponse:
    """
    Validate a single file and return the result.

    This endpoint performs the actual validation work without maintaining state.
    """
    logger.info(
        f"Worker received validation request for {request.filepath} with SHA: {request.file_sha}"
    )

    if validation_engine is None or gcp_bucket is None:
        logger.error("Validation engine or GCP bucket not initialized")
        return WorkerValidationResponse(
            status=ValidationStatus.CRASHED.value,
            reason="Worker not properly initialized",
        )

    try:
        state = await process_file(
            engine=validation_engine,
            gcp_bucket=gcp_bucket,
            filepath=request.filepath,
            sha=request.file_sha,
        )

        return WorkerValidationResponse(
            status=state.status.value,
            reason=state.reason,
            sample_count=state.sample_count,
        )
    except Exception as e:
        logger.error(f"Error validating {request.filepath}: {e}")
        return WorkerValidationResponse(
            status=ValidationStatus.CRASHED.value,
            reason=str(e),
        )


@app.post("/worker/validategroup", response_model=WorkerValidationResponse)
async def validate_group(
    request: WorkerGroupValidationRequest,
) -> WorkerValidationResponse:
    """
    Validate a group of files and return the result.

    This endpoint performs group validation without maintaining state.
    """
    logger.info(f"Worker received group validation request for {request.filepath}")

    if validation_engine is None or gcp_bucket is None:
        logger.error("Validation engine or GCP bucket not initialized")
        return WorkerValidationResponse(
            status=ValidationStatus.CRASHED.value,
            reason="Worker not properly initialized",
        )

    try:
        p_filepath = Path(request.filepath)
        filepaths = [
            str(p_filepath.with_name(f"{p_filepath.stem}-{i}{p_filepath.suffix}"))
            for i in range(request.file_data.group_size)
        ]

        state = await process_group_files(
            engine=validation_engine,
            gcp_bucket=gcp_bucket,
            filepaths=filepaths,
            file_data=request.file_data,
        )

        return WorkerValidationResponse(
            status=state.status.value,
            reason=state.reason,
            failing_indices=state.failing_indices,
            input_flops=state.input_flops,
            output_flops=state.output_flops,
            sample_count=state.sample_count,
        )
    except Exception as e:
        logger.error(f"Error validating group {request.filepath}: {e}")
        return WorkerValidationResponse(
            status=ValidationStatus.CRASHED.value,
            reason=str(e),
        )


@app.get("/worker/health")
async def health_check():
    """
    Health check endpoint for the worker.
    """
    global validation_engine

    if validation_engine is None:
        raise HTTPException(
            status_code=425, detail="Model is being loaded, please try again later"
        )

    if not validation_engine.is_model_loaded():
        raise HTTPException(
            status_code=425, detail="Model is being loaded, please try again later"
        )

    return {"status": "healthy", "message": "Worker is ready"}


@app.get("/worker/info")
async def worker_info():
    """
    Get information about this worker instance.
    """
    import socket

    hostname = socket.gethostname()
    ip_address = socket.gethostbyname(hostname)

    return {
        "hostname": hostname,
        "ip_address": ip_address,
        "model": validation_engine.model_name_or_path if validation_engine else None,
    }


def main():
    """Main function to start the worker server."""
    import argparse
    import uvicorn
    from toplocvalidator.file_processing import set_topk

    parser = argparse.ArgumentParser(description="TopLoc Worker Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8001, help="Port to bind to")
    parser.add_argument(
        "--topk", type=int, default=None, help="Top-k value for validation"
    )
    parser.add_argument(
        "--gcp-path", type=str, default="", help="GCP path for file retrieval"
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        required=True,
        help="Model name or path for validation",
    )
    parser.add_argument(
        "--tp", type=int, default=1, help="Tensor parallel size for the vllm engine"
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Path to custom validation config file",
    )
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level")

    args = parser.parse_args()

    # Set logging level
    logging.getLogger().setLevel(args.log_level)

    # Set top-k if provided
    if args.topk is not None:
        set_topk(args.topk)

    # Initialize GCP bucket
    if args.gcp_path:
        initialize_gcp_bucket(args.gcp_path)

    # Initialize validation engine
    global validation_engine
    validation_engine = ValidationEngine(
        model_name_or_path=args.model_name_or_path,
        tp=args.tp,
        config_path=args.config_path,
    )

    # Run the server
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
