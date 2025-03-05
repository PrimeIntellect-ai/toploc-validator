import os
from pathlib import Path
from toploc.utils import sha256sum
from leviticus import env
from leviticus.validation_server import ValidationStatus
from leviticus.batch_processing.validation_engine import ValidationEngine
from leviticus.file_retrieval.gcp import GcpBucket
from leviticus.file_processing import batch_from_jsonl
import logging
from typing import Optional

logger = logging.getLogger(__name__)

gcp_bucket: Optional[GcpBucket] = None
TMP_DIR = Path("/tmp/leviticus")
SAMPLING_RATE = 1.0


def initialize_gcp_bucket(gcp_path: str) -> None:
    """Initialize the GCP bucket with the given path."""
    global gcp_bucket
    gcp_bucket = GcpBucket(
        gcp_path=gcp_path, credentials_base64=os.environ["GCP_CREDENTIALS"]
    )


async def validate_file(
    engine: ValidationEngine, filename: str, sha: str
) -> ValidationStatus:
    """
    Validate the file using the validation engine.
    """
    if gcp_bucket is None:
        raise RuntimeError("GCP bucket not initialized")

    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)

        # Retrieve file
        gcp_bucket.pull(filename, TMP_DIR / filename)

        # Validate file
        if not env.SKIP_FILESHA_CHECK:
            sha_from_file = sha256sum(TMP_DIR / filename)
            if sha_from_file != sha:
                logger.info(
                    f"File {filename} has sha {sha_from_file}, but {sha} was given"
                )
                return ValidationStatus.REJECTED

        # Get InferenceEntries
        inference_entries = batch_from_jsonl(
            TMP_DIR / filename, sampling_rate=SAMPLING_RATE
        )

        # Schedule batch

        # Validate batch
        for entry in inference_entries:
            validity, message = engine.validate_entry(entry)
            if not validity:
                logger.info(f"Rejecting file {filename} because of {message}")
                return ValidationStatus.REJECTED

        return ValidationStatus.ACCEPTED
    except Exception as e:
        logger.error(f"Error validating file {filename}: {e}")
        return ValidationStatus.CRASHED
    finally:
        try:
            os.remove(TMP_DIR / filename)
        except Exception:
            pass
