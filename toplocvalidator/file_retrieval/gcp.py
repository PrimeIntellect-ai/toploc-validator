import json
import os
import base64
import threading
import logging
import time
from typing import Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor

from google.cloud import storage
from google.oauth2 import service_account
from google.api_core.exceptions import NotFound
from queue import Queue
from pathlib import Path

from toplocvalidator import env

logger = logging.getLogger(__name__)


def _get_accepted_flag_path(filepath: str) -> Path:
    return Path(filepath).parent / "accepted" / Path(filepath).name


class GcpBucket:
    """
    A class to handle file operations with Google Cloud Storage buckets.

    This class provides functionality to upload and download files to/from a GCP bucket,
    with support for asynchronous uploads using a queue-based worker thread.
    """

    def __init__(self, gcp_path: str, credentials_base64: str) -> None:
        """
        Initialize the GCP bucket connection.

        Args:
            gcp_path: GCS path in the format "gs://bucket-name/folder/path"
            credentials_base64: Base64 encoded GCP service account credentials JSON

        Raises:
            ValueError: If the gcp_path format is invalid
            json.JSONDecodeError: If credentials_base64 cannot be decoded to valid JSON
        """
        # Parse GCS path (e.g., "gs://bucket-name/folder/path")
        path = gcp_path.replace("gs://", "")
        path_parts = path.split("/")
        if not path_parts:
            raise ValueError("Invalid GCP path format")

        self.bucket_name: str = path_parts[0]
        self.destination_folder: str = "/".join(path_parts[1:])

        credentials_json = base64.b64decode(credentials_base64).decode("utf-8")
        credentials_info = json.loads(credentials_json)
        credentials = service_account.Credentials.from_service_account_info(
            credentials_info
        )

        self.client: storage.Client = storage.Client(credentials=credentials)
        self.bucket: storage.Bucket = self.client.bucket(self.bucket_name)
        logger.info(
            "Initialized GCP bucket: %s, folder: %s",
            self.bucket_name,
            self.destination_folder,
        )

        self.upload_queue: Queue[Optional[str]] = Queue()
        self.worker_thread: Optional[threading.Thread] = None
        self._start_upload_worker()
        self.thread_pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=4)

    def _start_upload_worker(self) -> None:
        """Start a background worker thread for handling file uploads."""

        def worker() -> None:
            while True:
                item = self.upload_queue.get()
                if item is None:
                    break
                try:
                    local_filename, remote_filename = item
                    self._push(
                        local_filename=local_filename, remote_filename=remote_filename
                    )
                except Exception as e:
                    logger.error("Error uploading %s: %s", local_filename, str(e))
                self.upload_queue.task_done()

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()

    def _push(self, local_filename: str, remote_filename: str) -> None:
        """
        Internal method to upload a file to GCP bucket.

        Args:
            local_filename: Local path to the file to be uploaded
            remote_filename: Desired name of the file in the GCP bucket

        Raises:
            storage.exceptions.GoogleCloudError: If upload fails
            FileNotFoundError: If the source file doesn't exist
        """
        destination_blob_name = os.path.join(self.destination_folder, remote_filename)
        logger.info(
            "Uploading %s to gs://%s/%s",
            local_filename,
            self.bucket_name,
            destination_blob_name,
        )

        blob = self.bucket.blob(destination_blob_name)
        blob.upload_from_filename(local_filename)
        logger.info(
            "Successfully uploaded %s to GCP bucket %s/%s",
            local_filename,
            self.bucket_name,
            destination_blob_name,
        )

    def push(self, local_filename: str, remote_filename: str | None = None) -> None:
        """
        Queue a file for upload to the GCP bucket.

        Args:
            local_filename: Local path to the file to be uploaded
            remote_filename: Optional name to use for the file in the bucket.
                           If not provided, uses the basename of local_filename
        """
        if remote_filename is None:
            remote_filename = os.path.basename(local_filename)
        self.upload_queue.put((local_filename, remote_filename))

    def pull(self, blob_name: str, destination_path: str) -> None:
        """
        Download a file from the GCP bucket to a local path.

        Args:
            blob_name: The name of the blob in the bucket to download
            destination_path: The local path where the file should be saved

        Raises:
            storage.exceptions.GoogleCloudError: If download fails
            OSError: If the destination path is invalid or not writable
        """
        full_blob_path = os.path.join(self.destination_folder, blob_name)
        parent_dir = Path(destination_path).parent
        parent_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Downloading gs://%s/%s to %s",
            self.bucket_name,
            full_blob_path,
            destination_path,
        )

        blob = self.bucket.blob(full_blob_path)
        blob.download_to_filename(destination_path)
        logger.info(
            "Successfully downloaded %s to %s", full_blob_path, destination_path
        )

    async def pull_async(
        self, blob_name: str, destination_path: str
    ) -> Exception | None:
        """
        Asynchronously download a file from the GCP bucket to a local path.

        Retries with exponential backoff if the file is not found, up to the
        configured timeout (GCP_PULL_TIMEOUT).

        Args:
            blob_name: The name of the blob in the bucket to download
            destination_path: The local path where the file should be saved

        Returns:
            None: If the download succeeds
            Exception: If the download fails after timeout
        """
        start_time = time.time()
        timeout = env.GCP_PULL_TIMEOUT
        loop = asyncio.get_running_loop()

        # Start with 1 second delay, double each retry up to 30 seconds
        delay = 1.0
        max_delay = 10.0

        last_exception = None
        attempt = 0

        while (time.time() - start_time) < timeout:
            try:
                await loop.run_in_executor(
                    self.thread_pool, self.pull, blob_name, destination_path
                )
                # Success - file was downloaded
                return None

            except Exception as e:
                logger.error(f"Error pulling {blob_name}: {e}")
                last_exception = e
                attempt += 1

                # Calculate remaining time
                elapsed = time.time() - start_time
                remaining = timeout - elapsed

                if remaining <= 0:
                    break

                # Wait for the shorter of: the delay or remaining time
                wait_time = min(delay, remaining)

                logger.debug(
                    f"File {blob_name} not found (attempt {attempt}), "
                    f"retrying in {wait_time:.1f}s (timeout in {remaining:.1f}s)"
                )

                await asyncio.sleep(wait_time)

                # Exponential backoff with max delay
                delay = min(delay * 2, max_delay)

        # Timeout reached
        logger.error(
            f"Timeout after {timeout}s waiting for file {blob_name}. "
            f"Made {attempt} attempts."
        )

        if last_exception:
            return last_exception
        else:
            # This shouldn't happen, but just in case
            return TimeoutError(f"Timeout waiting for file {blob_name}")

    def delete(self, blob_name: str) -> None:
        """
        Delete a file from the GCP bucket.

        Args:
            blob_name: The name of the blob in the bucket to delete

        Raises:
            storage.exceptions.GoogleCloudError: If deletion fails
            storage.exceptions.NotFound: If the blob doesn't exist
        """
        full_blob_path = os.path.join(self.destination_folder, blob_name)
        logger.info(
            "Deleting gs://%s/%s",
            self.bucket_name,
            full_blob_path,
        )

        blob = self.bucket.blob(full_blob_path)
        blob.delete()
        logger.info(
            "Successfully deleted %s from bucket %s",
            full_blob_path,
            self.bucket_name,
        )

    async def delete_async(self, blob_name: str) -> None:
        """
        Asynchronously delete a file from the GCP bucket.

        Args:
            blob_name: The name of the blob in the bucket to delete

        Raises:
            storage.exceptions.GoogleCloudError: If deletion fails
            storage.exceptions.NotFound: If the blob doesn't exist
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self.thread_pool, self.delete, blob_name)

    # TODO: async
    def set_accepted_flag(self, filepath: str, sample_count: int = 0) -> None:
        """Set the accepted flag for the given filepath.

        Args:
            filepath: The filepath to set the accepted flag for
            sample_count: The number of samples in the file
        """
        # Right now we just push a flag file to the bucket
        flag_file_path = env.TMP_DIR / f"{filepath}.accepted"
        flag_file_path.parent.mkdir(parents=True, exist_ok=True)

        # Write entry count as JSON data
        with open(flag_file_path, "w") as f:
            json.dump({"sample_count": sample_count}, f)

        self.push(flag_file_path, _get_accepted_flag_path(filepath))

    async def delete_accepted_flag(self, filepath: str) -> bool:
        """Delete the accepted flag for the given filepath."""
        try:
            await self.delete_async(_get_accepted_flag_path(filepath))
            return True
        except NotFound:
            return False

    def __del__(self) -> None:
        """
        Cleanup method to ensure the upload worker thread and thread pool are properly terminated.
        """
        if hasattr(self, "upload_queue"):
            self.upload_queue.put(None)
        if hasattr(self, "worker_thread") and self.worker_thread is not None:
            self.worker_thread.join()
        if hasattr(self, "thread_pool"):
            self.thread_pool.shutdown(wait=True)
