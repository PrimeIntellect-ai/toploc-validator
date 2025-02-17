import json
import os
import base64
import threading

from google.cloud import storage
from google.oauth2 import service_account
from queue import Queue


class GcpBucket:
    def __init__(self, gcp_path: str, credentials_base64: str):
        # Parse GCS path (e.g., "gs://bucket-name/folder/path")
        path = gcp_path.replace("gs://", "")
        self.bucket_name = path.split("/")[0]
        self.destination_folder = "/".join(path.split("/")[1:])

        credentials_json = base64.b64decode(credentials_base64).decode("utf-8")
        credentials_info = json.loads(credentials_json)
        credentials = service_account.Credentials.from_service_account_info(
            credentials_info
        )

        self.client = storage.Client(credentials=credentials)
        self.bucket = self.client.bucket(self.bucket_name)
        print(
            f"Initialized GCP bucket: {self.bucket_name}, folder: {self.destination_folder}"
        )

        self.upload_queue = Queue()
        self._start_upload_worker()

    def _start_upload_worker(self):
        def worker():
            while True:
                file_name = self.upload_queue.get()
                if file_name is None:
                    break
                try:
                    self._push(file_name=file_name)
                except Exception as e:
                    print(f"Error uploading {file_name}: {e}")
                self.upload_queue.task_done()

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()

    def _push(self, file_name: str):
        # Create the full destination path including folder
        destination_blob_name = os.path.join(
            self.destination_folder, os.path.basename(file_name)
        )
        print(
            f"Uploading {file_name} to gs://{self.bucket_name}/{destination_blob_name}"
        )

        # Upload the file
        blob = self.bucket.blob(destination_blob_name)
        blob.upload_from_filename(file_name)
        print(
            f"Successfully uploaded {file_name} to GCP bucket {self.bucket_name}/{destination_blob_name}"
        )

    def push(self, file_name: str):
        self.upload_queue.put(file_name)

    def pull(self, blob_name: str, destination_path: str) -> None:
        """
        Downloads a file from the GCP bucket to a local path.

        Args:
            blob_name: The name of the blob in the bucket to download
            destination_path: The local path where the file should be saved
        """
        # Create the full blob path including folder
        full_blob_path = os.path.join(self.destination_folder, blob_name)
        print(
            f"Downloading gs://{self.bucket_name}/{full_blob_path} to {destination_path}"
        )

        # Download the file
        blob = self.bucket.blob(full_blob_path)
        blob.download_to_filename(destination_path)
        print(f"Successfully downloaded {full_blob_path} to {destination_path}")

    def __del__(self):
        if hasattr(self, "upload_queue"):
            self.upload_queue.put(None)
        if hasattr(self, "worker_thread"):
            self.worker_thread.join()
