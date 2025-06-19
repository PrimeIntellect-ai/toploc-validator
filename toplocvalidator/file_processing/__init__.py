import math
import random
import json
from dataclasses import dataclass, field
from toploc import ProofPoly
import uuid
from typing import Any, Dict, Optional
import pyarrow.dataset as ds
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

TOPK = 128
PROOF_LENGTH = len(ProofPoly.null(TOPK).to_base64())
BYTES_PER_PROOF = len(ProofPoly.null(TOPK).to_bytes())


def set_topk(topk: int):
    if topk <= 0:
        raise ValueError(f"Invalid value for topk: {topk}. Must be a positive integer.")
    global TOPK
    TOPK = topk
    global PROOF_LENGTH
    PROOF_LENGTH = len(ProofPoly.null(TOPK).to_base64())
    global BYTES_PER_PROOF
    BYTES_PER_PROOF = len(ProofPoly.null(TOPK).to_bytes())


@dataclass
class InferenceEntry:
    prompt_ids: list[int]
    output_ids: list[int]
    proofs: list[ProofPoly]
    rid: str = field(default_factory=lambda: uuid.uuid4().hex)
    seed: Optional[int] = None
    temperature: Optional[float] = None


def batch_from_jsonl(
    file_path: str, sampling_rate: float = 1.0
) -> list[InferenceEntry]:
    """Load and parse inference entries from a JSONL file with optional random sampling.

    Args:
        file_path (str): Path to the JSONL file containing inference entries.
            Each line should be a JSON object with 'input_ids', 'output_ids', and 'proof' fields.
        sampling_rate (float, optional): Fraction of entries to randomly sample from the file.
            Must be between 0.0 and 1.0. Defaults to 1.0 (use all entries).

    Returns:
        list[InferenceEntry]: List of parsed InferenceEntry objects, potentially subsampled
            based on sampling_rate.

    Note:
        Each entry in the JSONL file must contain:
        - 'input_ids': List of integer token IDs for the prompt
        - 'output_ids': List of integer token IDs for the output
        - 'proof': String containing concatenated base64-encoded proof polynomials
    """
    ret = []
    with open(file_path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            entry = json.loads(line)
            ret.append(
                InferenceEntry(
                    prompt_ids=entry["input_ids"],
                    output_ids=entry["output_ids"],
                    proofs=[
                        ProofPoly.from_base64(entry["proof"][i : i + PROOF_LENGTH])
                        for i in range(0, len(entry["proof"]), PROOF_LENGTH)
                    ],
                    seed=entry.get("seed"),  # Handle optional seed field
                    temperature=entry.get(
                        "temperature"
                    ),  # Handle optional temperature field
                )
            )

    # TODO: Might be a bit faster if we find out how many lines there are in the file first and then sample from that
    if sampling_rate < 1.0:
        ret = random.sample(ret, int(math.ceil(len(ret) * sampling_rate)))
    return ret


def _read_parquet_files(file_path: str) -> list[Dict[str, Any]]:
    """
    Read parquet files from a specific step directory

    Args:
        file_path: Path to the dataset directory

    Returns:
        List of dictionaries containing the data from the parquet files
    """
    # Create dataset from parquet files
    dataset = ds.dataset(file_path, format="parquet")

    # Required columns we want to read
    required_columns = [
        "input_tokens",
        "output_tokens",
        "proofs",
    ]

    # Check if 'seed' column exists in the dataset
    if "seed" in dataset.schema.names:
        required_columns.append("seed")
        required_columns.append("temperature")
        has_seed = True
    else:
        has_seed = False

    # Read the data in batches
    scanner = dataset.scanner(columns=required_columns)
    results = []

    for batch in scanner.to_batches():
        if not all(
            col in batch.column_names
            for col in ["input_tokens", "output_tokens", "proofs"]
        ):
            logger.warning(
                f"Warning: Batch missing some required columns. Found: {batch.column_names}"
            )
            continue

        # Process each row in the batch
        if has_seed:
            for in_token, out_token, proof, seed, temperature in zip(
                batch["input_tokens"],
                batch["output_tokens"],
                batch["proofs"],
                batch["seed"],
                batch["temperature"],
            ):
                try:
                    results.append(
                        {
                            "input_ids": in_token.as_py(),
                            "output_ids": out_token.as_py(),
                            "proof": proof.as_py(),
                            "seed": seed.as_py(),
                            "temperature": temperature.as_py(),
                        }
                    )

                except Exception as e:
                    logger.warning(f"Error processing row: {e}")
        else:
            for in_token, out_token, proof in zip(
                batch["input_tokens"],
                batch["output_tokens"],
                batch["proofs"],
            ):
                try:
                    results.append(
                        {
                            "input_ids": in_token.as_py(),
                            "output_ids": out_token.as_py(),
                            "proof": proof.as_py(),
                        }
                    )

                except Exception as e:
                    logger.warning(f"Error processing row: {e}")

    return results


def batch_from_parquet(
    file_path: str, sampling_rate: float = 1.0
) -> list[InferenceEntry]:
    """Load and parse inference entries from parquet files with optional random sampling.

    Args:
        file_path (str): Path to the parquet file containing inference entries.
            Each line should be a parquet object with 'input_ids', 'output_ids', and 'proof' fields.
        sampling_rate (float, optional): Fraction of entries to randomly sample from the file.
            Must be between 0.0 and 1.0. Defaults to 1.0 (use all entries).

    Returns:
        list[InferenceEntry]: List of parsed InferenceEntry objects, potentially subsampled
            based on sampling_rate.
    """
    data = _read_parquet_files(file_path)
    ret = [
        InferenceEntry(
            prompt_ids=entry["input_ids"],
            output_ids=entry["output_ids"],
            proofs=[
                ProofPoly.from_bytes(entry["proof"][i : i + BYTES_PER_PROOF])
                for i in range(0, len(entry["proof"]), BYTES_PER_PROOF)
            ],
            seed=entry.get(
                "seed"
            ),  # Use .get() to handle cases where seed might not exist
            temperature=entry.get("temperature"),  # Handle optional temperature field
        )
        for entry in data
    ]

    if sampling_rate < 1.0:
        ret = random.sample(ret, int(math.ceil(len(ret) * sampling_rate)))
    return ret


def batch_from_file(
    file_path: Path, sampling_rate: float = 1.0
) -> list[InferenceEntry]:
    """Load and parse inference entries from a file with optional random sampling.

    Args:
        file_path (Path): Path to the file containing inference entries.
            Must be a parquet or jsonl file.
        sampling_rate (float, optional): Fraction of entries to randomly sample from the file.
            Must be between 0.0 and 1.0. Defaults to 1.0 (use all entries).

    Returns:
        list[InferenceEntry]: List of parsed InferenceEntry objects, potentially subsampled
            based on sampling_rate.
    Raises:
        ValueError: If the file is not a parquet or jsonl file.
    """
    if file_path.suffix == ".parquet":
        return batch_from_parquet(str(file_path), sampling_rate)
    elif file_path.suffix == ".jsonl":
        return batch_from_jsonl(str(file_path), sampling_rate)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")
