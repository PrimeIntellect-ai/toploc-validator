"""Validation server state management module."""

from typing import Dict, Optional
from dataclasses import dataclass, field
import asyncio
from enum import Enum
from datetime import datetime
from collections import namedtuple


class ValidationStatus(Enum):
    PENDING = "pending"
    CRASHED = "crashed"
    ACCEPTED = "accept"
    REJECTED = "reject"


@dataclass
class ValidationState:
    status: ValidationStatus = ValidationStatus.PENDING
    start_time: datetime = field(default_factory=datetime.now)


ValidationArgs = namedtuple("ValidationArgs", ["filename", "sha"])


class ValidationServer:
    def __init__(self):
        self.validation_states: Dict[str, ValidationState] = {}
        self.current_validation: Optional[str] = None
        # Lock for thread-safe operations
        self._lock = asyncio.Lock()
        # Queue for pending validations
        self._queue: asyncio.Queue[ValidationArgs] = asyncio.Queue()

    async def add_to_queue(self, request: ValidationArgs) -> None:
        """Add a filename to the validation queue.

        Args:
            filename (str): The filename to be validated.
        """
        async with self._lock:
            await self._queue.put(request)

    async def get_next_validation(self) -> ValidationArgs:
        """Get the next filename from the validation queue.
        This method will block until a filename is available.

        Returns:
            ValidationArgs: The next validation request to be processed.
        """
        async with self._lock:
            return await self._queue.get()

    async def queue_size(self) -> int:
        """Get the current size of the validation queue.

        Returns:
            int: Number of files waiting to be validated.
        """
        async with self._lock:
            return self._queue.qsize()

    async def is_busy(self) -> bool:
        """Check if the server is busy with a validation.

        Returns:
            bool: True if the server is busy, False otherwise.
        """
        async with self._lock:
            return self.current_validation is not None

    async def is_processed_before(self, filename: str) -> bool:
        """Check if the file has been processed before.

        Returns:
            bool: True if the file has been processed before, False otherwise.
        """
        async with self._lock:
            return filename in self.validation_states

    async def start_validation(self, filename: str) -> bool:
        """Start a new validation.

        Args:
            filename (str): The filename of the file to validate.

        Returns:
            bool: True if the validation was started, False if the server is busy.
        """
        async with self._lock:
            self.validation_states[filename] = ValidationState()
            if self.current_validation is not None:
                return False
            self.current_validation = filename
            return True

    async def complete_validation(self, filename: str, status: ValidationStatus):
        """Complete a validation.

        Args:
            filename (str): The filename of the file to validate.
            status (ValidationStatus): The status of the validation.

        Raises:
            ValueError: If the validation completion is unexpected (not the current validation).
        """
        async with self._lock:
            if filename != self.current_validation:
                raise ValueError("Unexpected validation completion")
            self.validation_states[filename].status = status
            self.current_validation = None
