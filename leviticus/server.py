"""Web server module for the Leviticus package."""

from fastapi import FastAPI, HTTPException, Body
from typing import Dict, Optional
import asyncio
from enum import Enum
from datetime import datetime
import random
import logging
from pydantic import BaseModel
import argparse

app = FastAPI()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

server_state = ValidationServer()

async def validate_file(filename: str):
    """
    Simulate file validation process.
    In a real implementation, you would add your actual validation logic here.
    """
    # Get validation time from app state
    validation_time = app.state.debug_validation_time
    print(f"Validation time: {validation_time}")
    
    # Simulate some processing time
    await asyncio.sleep(validation_time)
    
    # Simulate validation result (random for demonstration)
    return ValidationStatus.ACCEPTED if random.random() > 0.5 else ValidationStatus.REJECTED

class ValidationRequest(BaseModel):
    file_sha: str

@app.post("/validate/{filename}")
async def start_validation(filename: str, file_data: ValidationRequest):
    # Log the file SHA
    logger.info(f"Received validation request for {filename} with SHA: {file_data.file_sha}")

    # Check if server is already processing a validation
    if await server_state.is_busy():
        raise HTTPException(
            status_code=429,  # Too Many Requests
            detail=f"Server is busy processing {server_state.current_validation}. Please retry later."
        )
    
    # Try to start validation
    if not await server_state.start_validation(filename):
        raise HTTPException(
            status_code=429,
            detail="Server is busy. Please retry later."
        )
    
    # Start validation process in background
    async def process_validation():
        try:
            result = await validate_file(filename)
            await server_state.complete_validation(filename, result)
        except Exception as e:
            # In case of error, make sure to release the lock
            await server_state.complete_validation(filename, ValidationStatus.REJECTED)
            raise e

    # Run validation in background without waiting for it to complete
    asyncio.create_task(process_validation())
    
    return {"message": f"Validation started for {filename}"}

@app.get("/status/{filename}")
async def get_validation_status(filename: str):
    if filename not in server_state.validation_states:
        raise HTTPException(status_code=404, detail="File not found")
    
    return {
        "status": server_state.validation_states[filename].status.value,
        "is_current": filename == server_state.current_validation
    }

@app.get("/")
async def root():
    return {"message": "File Validation Server"}

def main():
    """Entry point for the CLI command."""
    parser = argparse.ArgumentParser(description='File Validation Server')
    parser.add_argument('--debug-validation-time', 
                       type=float, 
                       default=5.0,
                       help='Debug option: Set the validation sleep time in seconds (default: 5.0)')
    parser.add_argument('--port',
                       type=int,
                       default=8000,
                       help='Port to run the server on (default: 8000)')
    
    args = parser.parse_args()
    
    # Store validation time in app state so it's accessible to validate_file
    app.state.debug_validation_time = args.debug_validation_time
    
    # Print args table using rich
    from rich.table import Table
    from rich.console import Console
    
    console = Console()
    table = Table(title="Server Configuration")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Debug Validation Time", f"{args.debug_validation_time} seconds")
    table.add_row("Port", str(args.port))
    console.print(table)

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port)

if __name__ == "__main__":
    main()
