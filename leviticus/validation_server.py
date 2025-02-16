"""Validation server state management module."""

from typing import Dict, Optional
from dataclasses import dataclass, field
import asyncio
from enum import Enum
from datetime import datetime


class ValidationStatus(Enum):
    PENDING = "pending"
    CRASHED = "crashed"
    ACCEPTED = "accept"
    REJECTED = "reject"


@dataclass
class ValidationState:
    status: ValidationStatus = ValidationStatus.PENDING
    start_time: datetime = field(default_factory=datetime.now)


class ValidationServer:
    def __init__(self):
        self.validation_states: Dict[str, ValidationState] = {}
        self.current_validation: Optional[str] = None
        # Lock for thread-safe operations
        self._lock = asyncio.Lock()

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
            if self.current_validation is not None:
                return False
            self.current_validation = filename
            self.validation_states[filename] = ValidationState()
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
