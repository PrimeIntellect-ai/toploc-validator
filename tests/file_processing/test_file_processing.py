import json
import tempfile
import os
from typing import List
import pytest
from toploc import ProofPoly
from toplocvalidator.file_processing import batch_from_jsonl, TOPK, InferenceEntry


def create_test_jsonl(entries: List[dict]) -> str:
    """Helper function to create a temporary JSONL file with test data.

    Args:
        entries (List[dict]): List of entries to write to the file

    Returns:
        str: Path to the created temporary file
    """
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")
    return path


@pytest.fixture
def sample_entries() -> List[dict]:
    """Fixture providing sample entries for testing."""
    proof = ProofPoly.null(TOPK).to_base64()
    return [
        {"input_ids": [1, 2, 3], "output_ids": [4, 5, 6], "proof": proof},
        {"input_ids": [7, 8, 9], "output_ids": [10, 11, 12], "proof": proof * 2},
        {"input_ids": [13, 14, 15], "output_ids": [16, 17, 18], "proof": proof * 3},
    ]


def test_batch_from_jsonl_full_read(sample_entries):
    """Test reading all entries from a JSONL file."""
    file_path = create_test_jsonl(sample_entries)

    try:
        result = batch_from_jsonl(file_path)

        assert len(result) == 3
        assert all(isinstance(i, InferenceEntry) for i in result)
        assert result[0].prompt_ids == [1, 2, 3]
        assert result[0].output_ids == [4, 5, 6]
        assert len(result[0].proofs) == 1
        assert len(result[1].proofs) == 2
        assert len(result[2].proofs) == 3
        assert isinstance(result[0].proofs[0], ProofPoly)
    finally:
        os.remove(file_path)


def test_batch_from_jsonl_sampling(sample_entries):
    """Test sampling entries from a JSONL file."""
    file_path = create_test_jsonl(sample_entries)

    try:
        result = batch_from_jsonl(file_path, sampling_rate=0.5)

        # With 3 entries and 0.5 sampling rate, we expect 2 entries (ceil(3 * 0.5))
        assert len(result) == 2

        # Verify that all returned entries are valid
        for entry in result:
            assert isinstance(entry, InferenceEntry)
            assert isinstance(entry.prompt_ids, list)
            assert isinstance(entry.output_ids, list)
            assert isinstance(entry.proofs[0], ProofPoly)
    finally:
        os.remove(file_path)


def test_batch_from_jsonl_empty_file():
    """Test reading from an empty file."""
    file_path = create_test_jsonl([])

    try:
        result = batch_from_jsonl(file_path)
        assert len(result) == 0
    finally:
        os.remove(file_path)


def test_batch_from_jsonl_invalid_json():
    """Test handling of invalid JSON in the file."""
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, "w") as f:
        f.write('{"input_ids": [1, 2, 3]}\n')  # Missing required fields
        f.write("invalid json\n")

    try:
        with pytest.raises(Exception):
            batch_from_jsonl(path)
    finally:
        os.remove(path)
