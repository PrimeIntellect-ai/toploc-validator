from datasets import load_dataset
from transformers import AutoTokenizer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import PreTrainedTokenizer


_tokenizers: dict[str, "PreTrainedTokenizer"] = {}
_datasets: dict[str, "Dataset"] = {}


def get_dataset(dataset_name: str):
    """Cache the dataset"""
    if dataset_name not in _datasets:
        _datasets[dataset_name] = load_dataset(dataset_name, split="train")
    return _datasets[dataset_name]


def get_tokenizer(tokenizer_name: str):
    """Cache the tokenizer"""
    if tokenizer_name not in _tokenizers:
        _tokenizers[tokenizer_name] = AutoTokenizer.from_pretrained(tokenizer_name)
    return _tokenizers[tokenizer_name]
