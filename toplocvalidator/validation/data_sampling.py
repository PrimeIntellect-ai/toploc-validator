from typing import TYPE_CHECKING
from datasets import load_dataset
import numpy as np
from transformers import AutoTokenizer
import logging

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import PreTrainedTokenizer

_tokenizers: dict[str, "PreTrainedTokenizer"] = {}
_datasets: dict[str, "Dataset"] = {}

logger = logging.getLogger(__name__)


def _get_dataset(dataset_name: str):
    """Cache the dataset"""
    if dataset_name not in _datasets:
        _datasets[dataset_name] = load_dataset(dataset_name, split="train")
    return _datasets[dataset_name]


def _get_tokenizer(tokenizer_name: str):
    """Cache the tokenizer"""
    if tokenizer_name not in _tokenizers:
        _tokenizers[tokenizer_name] = AutoTokenizer.from_pretrained(tokenizer_name)
    return _tokenizers[tokenizer_name]


def check_input_ids(
    input_ids: list[list[int]],
    tokenizer_name: str,
    dataset_name: str,
    group_id: str,
    file_number: int,
    sampling_batch_size: int = 8,
    sampling_n: int = 1,
) -> tuple[bool, str]:
    """Check if sampling of input_ids is correct

    Returns:
        bool: True if the sampling is correct, False otherwise
        str: Error message if the sampling is incorrect, empty string otherwise
    """
    if len(input_ids) != sampling_n * sampling_batch_size:
        return False, f"len(input_ids) != {sampling_n=} * {sampling_batch_size=}"

    # Generator calculation
    node_address_int = int(group_id, 16)
    generator = np.random.default_rng(node_address_int + file_number)

    # Get batch
    ori_dataset = _get_dataset(dataset_name)
    batch = ori_dataset.select(
        generator.integers(0, len(ori_dataset), sampling_batch_size)
    )

    # TODO: How do we standardize with prime-rl?
    length_prompt_additions = ["" for _ in range(len(batch))]
    messages = [
        [
            {"role": "user", "content": item["prompt"] + length_prompt},
            {"role": "assistant", "content": "<think>\n"},
        ]
        for item, length_prompt in zip(batch, length_prompt_additions)
    ]
    prompts = _get_tokenizer(tokenizer_name).apply_chat_template(
        messages, tokenize=True, continue_final_message=True
    )
    for i in range(sampling_batch_size):
        for j in range(sampling_n):
            if input_ids[i * sampling_n + j] != prompts[i]:
                logger.info(input_ids[i * sampling_n + j])
                logger.info(prompts[i])

                logger.info(
                    _get_tokenizer(tokenizer_name).decode(input_ids[i * sampling_n + j])
                )
                logger.info(_get_tokenizer(tokenizer_name).decode(prompts[i]))
                return False, f"input_ids[{i * sampling_n + j}] != prompts[{i}]"
    return True, ""
