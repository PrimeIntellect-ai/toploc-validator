import os
from toploc.utils import sha256sum
from leviticus import env
from leviticus.validation_server import ValidationStatus
from leviticus.batch_processing.validation_engine import ValidationEngine
from leviticus.file_retrieval.gcp import GcpBucket
from leviticus.file_processing import batch_from_jsonl
import logging
from typing import Optional
from google.api_core.exceptions import NotFound

logger = logging.getLogger(__name__)

gcp_bucket: Optional[GcpBucket] = None


def initialize_gcp_bucket(gcp_path: str) -> None:
    """Initialize the GCP bucket with the given path."""
    global gcp_bucket
    gcp_bucket = GcpBucket(
        gcp_path=gcp_path, credentials_base64=os.environ["GCP_CREDENTIALS"]
    )


def set_accepted_flag(filename: str) -> None:
    """Set the accepted flag for the given filename."""
    # Right now we just push a flag file to the bucket
    with open(env.TMP_DIR / f"{filename}.accepted", "w") as f:
        f.write("")
    gcp_bucket.push(env.TMP_DIR / f"{filename}.accepted", f"accepted/{filename}")


async def delete_accepted_flag(filename: str) -> bool:
    """Delete the accepted flag for the given filename."""
    try:
        gcp_bucket.delete(f"accepted/{filename}")
        return True
    except NotFound:
        return False


async def validate_file(
    engine: ValidationEngine, filename: str, sha: str
) -> ValidationStatus:
    """
    Validate the file using the validation engine.
    """
    if gcp_bucket is None:
        raise RuntimeError("GCP bucket not initialized")

    try:
        env.TMP_DIR.mkdir(parents=True, exist_ok=True)

        # Retrieve file
        await gcp_bucket.pull_async(filename, env.TMP_DIR / filename)

        # Validate file
        if not env.SKIP_FILESHA_CHECK:
            sha_from_file = sha256sum(env.TMP_DIR / filename)
            if sha_from_file != sha:
                logger.info(
                    f"File {filename} has sha {sha_from_file}, but {sha} was given"
                )
                return ValidationStatus.REJECTED

        # Get InferenceEntries
        inference_entries = batch_from_jsonl(
            env.TMP_DIR / filename, sampling_rate=engine.config.sampling_rate
        )

        # Schedule batch

        # Validate batch
        for entry in inference_entries:
            validity, message = await engine.validate_entry(entry)
            if not validity:
                logger.info(f"Rejecting file {filename} because of {message}")
                return ValidationStatus.REJECTED

        set_accepted_flag(filename)
        return ValidationStatus.ACCEPTED
    except Exception as e:
        logger.error(f"Error validating file {filename}: {e}")
        return ValidationStatus.CRASHED
    finally:
        try:
            os.remove(env.TMP_DIR / filename)
        except Exception:
            pass
