import os
from toploc.utils import sha256sum
from toplocvalidator import env
from toplocvalidator.validation_server import ValidationStatus, ValidationState
from toplocvalidator.batch_processing.validation_engine import ValidationEngine
from toplocvalidator.file_retrieval.gcp import GcpBucket
from toplocvalidator.file_processing import batch_from_jsonl, batch_from_parquet
import logging
from typing import Optional
from google.api_core.exceptions import NotFound
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
from toplocvalidator.parquet_stuff import load_parquet_other_checks
import asyncio

logger = logging.getLogger(__name__)

gcp_bucket: Optional[GcpBucket] = None


pa_schema = pa.schema(
    [
        ("input_tokens", pa.list_(pa.int32())),
        ("output_tokens", pa.list_(pa.int32())),
        ("input_logprobs", pa.list_(pa.float32())),
        ("output_logprobs", pa.list_(pa.float32())),
        ("advantages", pa.float32()),
        ("rewards", pa.float32()),
        ("task_rewards", pa.float32()),
        ("length_penalties", pa.float32()),
        ("proofs", pa.binary()),
        ("step", pa.int32()),
        ("target_lengths", pa.int32()),
    ]
)


def initialize_gcp_bucket(gcp_path: str) -> None:
    """Initialize the GCP bucket with the given path."""
    global gcp_bucket
    if env.GCP_CREDENTIALS == "":
        raise RuntimeError(
            "GCP credentials not set. Please set the GCP_CREDENTIALS environment variable."
        )
    gcp_bucket = GcpBucket(gcp_path=gcp_path, credentials_base64=env.GCP_CREDENTIALS)


def _get_accepted_flag_path(filepath: str) -> bool:
    return Path(filepath).parent / "accepted" / Path(filepath).name


def set_accepted_flag(filepath: str) -> None:
    """Set the accepted flag for the given filepath."""
    # Right now we just push a flag file to the bucket
    with open(env.TMP_DIR / f"{filepath}.accepted", "w") as f:
        f.write("1")
    gcp_bucket.push(
        env.TMP_DIR / f"{filepath}.accepted", _get_accepted_flag_path(filepath)
    )


async def delete_accepted_flag(filepath: str) -> bool:
    """Delete the accepted flag for the given filepath."""
    try:
        gcp_bucket.delete(_get_accepted_flag_path(filepath))
        return True
    except NotFound:
        return False


async def validate_file(
    engine: ValidationEngine, filepath: str, sha: str
) -> ValidationStatus:
    """
    Validate the file using the validation engine.
    """
    if gcp_bucket is None:
        raise RuntimeError("GCP bucket not initialized")

    try:
        env.TMP_DIR.mkdir(parents=True, exist_ok=True)

        # Retrieve file
        pull_result = await gcp_bucket.pull_async(filepath, env.TMP_DIR / filepath)
        # TODO: Use more specific exceptions
        if pull_result is not None:
            return ValidationStatus.MISSING

        # Validate file
        if not env.SKIP_FILESHA_CHECK:
            sha_from_file = sha256sum(env.TMP_DIR / filepath)
            if sha_from_file != sha:
                logger.info(
                    f"File {filepath} has sha {sha_from_file}, but {sha} was given"
                )
                return ValidationStatus.REJECTED

        # Get InferenceEntries
        if filepath.endswith(".parquet"):
            inference_entries = batch_from_parquet(
                env.TMP_DIR / filepath, sampling_rate=env.TOPLOC_SAMPLING_RATE
            )
        elif filepath.endswith(".jsonl"):
            raise ValueError("JSONL files are not supported for Intellect-2")
            inference_entries = batch_from_jsonl(
                env.TMP_DIR / filepath, sampling_rate=env.TOPLOC_SAMPLING_RATE
            )
        else:
            raise ValueError(f"Unsupported file type: {filepath}")

        # Check parquet schema
        def validate_schema_pa_file(file: Path):
            """Check if the schema of the parquet file is the same as the schema of the pa_schema"""
            try:
                parquet_schema = pq.read_schema(file)
                return parquet_schema.equals(pa_schema)
            except Exception as e:
                logger.error(f"Error reading schema for file {file}: {e}")
                return False

        if filepath.endswith(".parquet"):
            if not validate_schema_pa_file(env.TMP_DIR / filepath):
                return ValidationStatus.REJECTED
            if not load_parquet_other_checks(env.TMP_DIR / filepath):
                return ValidationStatus.REJECTED

        # Schedule batch

        # Validate batch
        if env.USE_STEP_RELOAD:
            step = int(filepath.split("/")[-2].split("_")[-1])
            if step is None:
                raise ValueError(f"Step not found in filepath: {filepath}")
            # TODO: We cant go back to 0 atm
            step = max(step - env.ASYNC_LEVEL, 0)
        else:
            step = None

        validity, message = await engine.validate_entries(inference_entries, step)
        if validity == ValidationStatus.REJECTED:
            logger.info(f"Rejecting file {filepath} because of {message}")
            return ValidationStatus.REJECTED
        elif validity == ValidationStatus.CRASHED:
            logger.error(f"Error validating file {filepath}: {message}")
            return ValidationStatus.CRASHED
        else:
            logger.info(f"Accepting file {filepath}")
        return ValidationStatus.ACCEPTED
    except Exception as e:
        logger.error(f"Error validating file {filepath}: {e}")
        return ValidationStatus.CRASHED
    finally:
        try:
            os.remove(env.TMP_DIR / filepath)
        except Exception:
            pass

async def validate_group_files(
    engine: ValidationEngine,
    filepaths: list[str],
    shas: list[str],
) -> ValidationState:
    """Validate a group of files."""
    if gcp_bucket is None:
        raise RuntimeError("GCP bucket not initialized")

    try:
        # TODO: Move to lifespan
        env.TMP_DIR.mkdir(parents=True, exist_ok=True)

        # Retrieve file
        pull_tasks = [gcp_bucket.pull_async(filepath, env.TMP_DIR / filepath) for filepath in filepaths]
        pull_results = await asyncio.gather(*pull_tasks)
        for filepath, pull_result in zip(filepaths, pull_results):
            if pull_result is not None:
                try:
                    message = " ".join(pull_results[0].message.split(" ")[2:])
                except:
                    message = str(pull_result)
                return ValidationState(status=ValidationStatus.MISSING, reason=f"Error pulling {filepath}: {message}")

        # Validate file
        if not env.SKIP_FILESHA_CHECK:
            # TODO: Parallelize and async so we dont block
            for i, filepath, sha in zip(range(len(filepaths)), filepaths, shas):
                sha_from_file = sha256sum(env.TMP_DIR / filepath)
                if sha_from_file != sha:
                    logger.info(
                        f"File {filepath} has sha {sha_from_file}, but {sha} was given"
                    )
                    return ValidationState(
                        status=ValidationStatus.REJECTED,
                        reason=f"File {filepath} has incorrect file sha ({sha} given)",
                        failing_indices=[i],
                    )

        return ValidationState(status=ValidationStatus.ACCEPTED)
        # Get InferenceEntries
        if filepath.endswith(".parquet"):
            inference_entries = batch_from_parquet(
                env.TMP_DIR / filepath, sampling_rate=env.TOPLOC_SAMPLING_RATE
            )
        elif filepath.endswith(".jsonl"):
            raise ValueError("JSONL files are not supported for Intellect-2")
            inference_entries = batch_from_jsonl(
                env.TMP_DIR / filepath, sampling_rate=env.TOPLOC_SAMPLING_RATE
            )
        else:
            raise ValueError(f"Unsupported file type: {filepath}")

        # Check parquet schema
        def validate_schema_pa_file(file: Path):
            """Check if the schema of the parquet file is the same as the schema of the pa_schema"""
            try:
                parquet_schema = pq.read_schema(file)
                return parquet_schema.equals(pa_schema)
            except Exception as e:
                logger.error(f"Error reading schema for file {file}: {e}")
                return False

        if filepath.endswith(".parquet"):
            if not validate_schema_pa_file(env.TMP_DIR / filepath):
                return ValidationStatus.REJECTED
            if not load_parquet_other_checks(env.TMP_DIR / filepath):
                return ValidationStatus.REJECTED

        # Schedule batch

        # Validate batch
        if env.USE_STEP_RELOAD:
            step = int(filepath.split("/")[-2].split("_")[-1])
            if step is None:
                raise ValueError(f"Step not found in filepath: {filepath}")
            # TODO: We cant go back to 0 atm
            step = max(step - env.ASYNC_LEVEL, 0)
        else:
            step = None

        validity, message = await engine.validate_entries(inference_entries, step)
        if validity == ValidationStatus.REJECTED:
            logger.info(f"Rejecting file {filepath} because of {message}")
            return ValidationStatus.REJECTED
        elif validity == ValidationStatus.CRASHED:
            logger.error(f"Error validating file {filepath}: {message}")
            return ValidationStatus.CRASHED
        else:
            logger.info(f"Accepting file {filepath}")
        return ValidationStatus.ACCEPTED
    except Exception as e:
        logger.error(f"Error validating file {filepath}: {e}")
        return ValidationStatus.CRASHED
    finally:
        try:
            os.remove(env.TMP_DIR / filepath)
        except Exception:
            pass
