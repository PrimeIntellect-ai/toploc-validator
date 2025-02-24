import os
from pathlib import Path
from leviticus.validation_server import ValidationStatus
from leviticus.batch_processing.validation_engine import ValidationEngine
from leviticus.file_retrieval.gcp import GcpBucket
from leviticus.file_processing import batch_from_jsonl
import logging

logger = logging.getLogger(__name__)

GCP_PATH = "toploc-testing/run0"
gcp_bucket = GcpBucket(
    gcp_path=GCP_PATH, credentials_base64=os.environ["GCP_CREDENTIALS"]
)
TMP_DIR = Path("/tmp/leviticus")
SAMPLING_RATE = 1.0


async def validate_file(
    engine: ValidationEngine, filename: str, sha: str
) -> ValidationStatus:
    """
    Validate the file using the validation engine.
    """
    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)

        # Retrieve file
        gcp_bucket.pull(filename, TMP_DIR / filename)

        # Validate file

        # Get InferenceEntries
        inference_entries = batch_from_jsonl(
            TMP_DIR / filename, sampling_rate=SAMPLING_RATE
        )

        # Schedule batch
        print(len(inference_entries))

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
