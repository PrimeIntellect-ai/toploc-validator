"""
ValidationState management
- Handles storing the current state of validation for requests which are identified by filepath

Note:
- The ValidationStateManager will be called from the main server thread, so we make methods async to avoid blocking.
"""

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
    reason: str = ""
    failing_indices: list[int] = field(default_factory=list)
    input_flops: int = 0
    output_flops: int = 0
    sample_count: int = 0  # Not kept by the server, just used by flag upload


class ValidationStateManager:
    def __init__(self):
        self.validation_states: Dict[str, ValidationState] = {}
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
            return True

    async def complete_validation(
        self,
        filepath: str,
        status: ValidationStatus,
        reason: str | None = None,
        failing_indices: list[int] | None = None,
        input_flops: int | None = None,
        output_flops: int | None = None,
    ):
        """Complete a validation.

        Args:
            filepath (str): The filepath of the file to validate.
            status (ValidationStatus): The status of the validation.
            reason (str | None): The reason for the validation status.
            failing_indices (list[int] | None): The indices of the failing rows.
            input_flops (int | None): The input flops of the validation.
            output_flops (int | None): The output flops of the validation.

        Raises:
            ValueError: If the validation completion is unexpected (not the current validation).
        """
        async with self._lock:
            self.validation_states[filepath].status = status
            if reason is not None:
                self.validation_states[filepath].reason = reason
            if failing_indices is not None:
                self.validation_states[filepath].failing_indices = failing_indices
            if input_flops is not None:
                self.validation_states[filepath].input_flops = input_flops
            if output_flops is not None:
                self.validation_states[filepath].output_flops = output_flops
