import math
import random
import json
from dataclasses import dataclass, field
from toploc import ProofPoly
import uuid

TOPK = 128
PROOF_LENGTH = len(ProofPoly.null(TOPK).to_base64())


@dataclass
class InferenceEntry:
    prompt_ids: list[int]
    output_ids: list[int]
    proofs: list[ProofPoly]
    rid: str = field(default_factory=lambda: uuid.uuid4().hex)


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
                )
            )

    # TODO: Might be a bit faster if we find out how many lines there are in the file first and then sample from that
    if sampling_rate < 1.0:
        ret = random.sample(ret, int(math.ceil(len(ret) * sampling_rate)))
    return ret
