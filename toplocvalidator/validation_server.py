"""Validation server state management module."""

from typing import Dict
from dataclasses import dataclass, field
import asyncio
from enum import Enum
from datetime import datetime


class ValidationStatus(Enum):
    PENDING = "pending"
    CRASHED = "crashed"
    ACCEPTED = "accept"
    REJECTED = "reject"
    MISSING = "missing"


@dataclass
class ValidationState:
    status: ValidationStatus = ValidationStatus.PENDING
    start_time: datetime = field(default_factory=datetime.now)


class ValidationServer:
    def __init__(self):
        self.validation_states: Dict[str, ValidationState] = {}
        self.validation_reasons: Dict[str, str] = {}
        # Lock for thread-safe operations
        self._lock = asyncio.Lock()

    async def is_processed_before(self, filepath: str) -> bool:
        """Check if the file has been processed before.

        Returns:
            bool: True if the file has been processed before, False otherwise.
        """
        async with self._lock:
            return filepath in self.validation_states

    async def start_validation(self, filepath: str) -> bool:
        """Start a new validation.

        Args:
            filepath (str): The filepath of the file to validate.

        Returns:
            bool: True if the validation was started, False if the server is busy.
        """
        async with self._lock:
            self.validation_states[filepath] = ValidationState()
            self.validation_reasons[filepath] = ""
            return True

    async def complete_validation(self, filepath: str, status: ValidationStatus, reason: str | None = None):
        """Complete a validation.

        Args:
            filepath (str): The filepath of the file to validate.
            status (ValidationStatus): The status of the validation.
            reason (str | None): The reason for the validation status.

        Raises:
            ValueError: If the validation completion is unexpected (not the current validation).
        """
        async with self._lock:
            self.validation_states[filepath].status = status
            self.validation_reasons[filepath] = reason
