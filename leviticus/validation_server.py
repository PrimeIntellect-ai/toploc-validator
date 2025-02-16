"""Validation server state management module."""

from typing import Dict, Optional
import asyncio
from enum import Enum
from datetime import datetime


class ValidationStatus(Enum):
    PENDING = "pending"
    ACCEPTED = "accept"
    REJECTED = "reject"


class ValidationState:
    def __init__(self):
        self.status: ValidationStatus = ValidationStatus.PENDING
        self.start_time: datetime = datetime.now()


class ValidationServer:
    def __init__(self):
        self.validation_states: Dict[str, ValidationState] = {}
        self.current_validation: Optional[str] = None
        self.lock = asyncio.Lock()

    async def is_busy(self) -> bool:
        async with self.lock:
            return self.current_validation is not None

    async def start_validation(self, filename: str) -> bool:
        async with self.lock:
            if self.current_validation is not None:
                return False
            self.current_validation = filename
            self.validation_states[filename] = ValidationState()
            return True

    async def complete_validation(self, filename: str, status: ValidationStatus):
        async with self.lock:
            if filename != self.current_validation:
                raise ValueError("Unexpected validation completion")
            self.validation_states[filename].status = status
            self.current_validation = None
