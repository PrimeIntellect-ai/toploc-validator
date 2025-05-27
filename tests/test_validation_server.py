import pytest
from datetime import datetime
from toplocvalidator.validation_server import (
    ValidationStateManager,
    ValidationStatus,
    ValidationState,
)

default_state = ValidationState()


@pytest.mark.asyncio
async def test_start_validation() -> None:
    # Test starting a new validation
    state_manager = ValidationStateManager()
    result = await state_manager.start_validation("test.txt")
    assert result is True

    # Verify the state was created correctly
    async with state_manager._lock:
        state = state_manager.validation_states["test.txt"]
        assert isinstance(state, ValidationState)
        assert state.status == ValidationStatus.PENDING
        assert isinstance(state.start_time, datetime)

        assert state.reason == default_state.reason
        assert state.failing_indices == default_state.failing_indices
        assert state.input_flops == default_state.input_flops
        assert state.output_flops == default_state.output_flops


@pytest.mark.asyncio
async def test_is_processed_before() -> None:
    # Test file that hasn't been processed
    state_manager = ValidationStateManager()
    result = await state_manager.is_processed_before("nonexistent.txt")
    assert result is False

    # Test file after processing
    await state_manager.start_validation("test.txt")
    result = await state_manager.is_processed_before("test.txt")
    assert result is True


@pytest.mark.asyncio
async def test_complete_validation() -> None:
    # Start validation
    state_manager = ValidationStateManager()
    await state_manager.start_validation("test.txt")

    # Complete validation with all parameters
    await state_manager.complete_validation(
        filepath="test.txt",
        status=ValidationStatus.REJECTED,
        reason="Failed validation",
        failing_indices=[1, 2, 3],
        input_flops=100,
        output_flops=200,
    )

    # Verify all fields were updated
    async with state_manager._lock:
        state = state_manager.validation_states["test.txt"]
        assert state.status == ValidationStatus.REJECTED
        assert state.reason == "Failed validation"
        assert state.failing_indices == [1, 2, 3]
        assert state.input_flops == 100
        assert state.output_flops == 200


@pytest.mark.asyncio
async def test_complete_validation_partial_update() -> None:
    # Start validation
    state_manager = ValidationStateManager()
    await state_manager.start_validation("test.txt")

    # Complete validation with only status
    await state_manager.complete_validation(
        filepath="test.txt", status=ValidationStatus.ACCEPTED
    )

    # Verify only status was updated, other fields remain default
    async with state_manager._lock:
        state = state_manager.validation_states["test.txt"]
        assert state.status == ValidationStatus.ACCEPTED
        assert state.reason == default_state.reason
        assert state.failing_indices == default_state.failing_indices
        assert state.input_flops == default_state.input_flops
        assert state.output_flops == default_state.output_flops
