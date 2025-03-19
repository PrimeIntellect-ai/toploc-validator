import os
import tempfile
import pytest
from toplocvalidator.file_retrieval.gcp import GcpBucket


@pytest.fixture
def gcp_bucket() -> GcpBucket:
    """
    Creates a GCP bucket instance for testing.
    Requires GCP_PATH and GCP_CREDENTIALS environment variables to be set.
    """
    gcp_path = os.environ.get("GCP_PATH")
    gcp_credentials = os.environ.get("GCP_CREDENTIALS")

    if not gcp_path or not gcp_credentials:
        pytest.skip("GCP credentials not configured")

    return GcpBucket(gcp_path=gcp_path, credentials_base64=gcp_credentials)


def test_push_pull(gcp_bucket: GcpBucket) -> None:
    """Test pushing and pulling a file to/from GCP bucket."""
    # Create a temporary file with some content
    test_content = "Hello, GCP Storage!"
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as temp_file:
        temp_file.write(test_content)
        source_path = temp_file.name

    try:
        # Push the file to GCP
        gcp_bucket.push(source_path)

        # Wait for the async upload to complete
        gcp_bucket.upload_queue.put(None)
        gcp_bucket.worker_thread.join()

        # Create a new temporary file for downloading
        with tempfile.NamedTemporaryFile(delete=False) as download_file:
            download_path = download_file.name

        try:
            # Pull the file back
            blob_name = os.path.basename(source_path)
            gcp_bucket.pull(blob_name, download_path)

            # Verify the contents
            with open(download_path, "r") as f:
                downloaded_content = f.read()

            assert downloaded_content == test_content

        finally:
            # Clean up the downloaded file
            os.unlink(download_path)

    finally:
        # Clean up the source file
        os.unlink(source_path)
