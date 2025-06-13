import pandas as pd
import numpy as np
import logging

from toplocvalidator.validation.utils import get_dataset, get_tokenizer

logger = logging.getLogger(__name__)


def check_input_ids(
    file_path: str,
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
    df = pd.read_parquet(file_path)
    tokenizer = get_tokenizer(tokenizer_name)
    input_ids = [i.tolist() for i in df["input_tokens"]]

    if (
        df["input_tokens"].apply(max).max() >= len(tokenizer.vocab)
        or df["input_tokens"].apply(min).min() < 0
    ):
        return (
            False,
            f"Input Token ID out of vocabulary range [0, {len(tokenizer.vocab) - 1}]",
        )
    if (
        df["output_tokens"].apply(max).max() >= len(tokenizer.vocab)
        or df["output_tokens"].apply(min).min() < 0
    ):
        return (
            False,
            f"Output Token ID out of vocabulary range [0, {len(tokenizer.vocab) - 1}]",
        )

    if len(input_ids) != sampling_n * sampling_batch_size:
        return False, f"len(input_ids) != {sampling_n=} * {sampling_batch_size=}"

    # Generator calculation
    node_address_int = int(group_id, 16)
    generator = np.random.default_rng(node_address_int + file_number)

    # Get batch
    ori_dataset = get_dataset(dataset_name)
    indices = generator.integers(0, len(ori_dataset), sampling_batch_size)
    batch = ori_dataset.select(indices)

    for i in range(sampling_batch_size):
        for j in range(sampling_n):
            if df["prompt"][i * sampling_n + j] != batch["prompt"][i]:
                logger.info("--- Input ---")
                logger.info(df["prompt"][i * sampling_n + j])
                logger.info("--- Validator ---")
                logger.info(batch["prompt"][i])
                logger.info("--- End ---")
                logger.info(
                    f"Node address + file number: {node_address_int + file_number}, Indices: {indices}"
                )
                return False, f"prompt[{i * sampling_n + j}] != batch['prompt'][{i}]"

    for output_tokens, completion in zip(df["output_tokens"], df["completion"]):
        decoded_completion = tokenizer.decode(
            output_tokens.tolist(), skip_special_tokens=True
        )
        # Sometimes weird tokens appear at the end of the completion
        # Not sure what thats about but truncating here works for now
        if decoded_completion[: len(completion)] != completion:
            logger.info("--- Output ---")
            logger.info(decoded_completion)
            logger.info("--- Validator ---")
            logger.info(completion)
            logger.info("--- End ---")
            return False, "tokenizer.decode(output_tokens.tolist()) != completion"

    # TODO: How do we standardize with prime-rl?
    prompts = format_prompts(batch["prompt"], tokenizer)
    for i in range(sampling_batch_size):
        for j in range(sampling_n):
            if input_ids[i * sampling_n + j] != prompts[i]:
                logger.info("--- Input ---")
                logger.info(input_ids[i * sampling_n + j])
                logger.info("--- Validator ---")
                logger.info(prompts[i])
                logger.info("--- End ---")
                logger.info(
                    f"Node address + file number: {node_address_int + file_number}, Indices: {indices}"
                )
                logger.info("--- Decoded Input ---")
                logger.info(tokenizer.decode(input_ids[i * sampling_n + j]))
                logger.info("--- Decoded Validator ---")
                logger.info(tokenizer.decode(prompts[i]))
                logger.info("--- End ---")
                return False, f"input_ids[{i * sampling_n + j}] != prompts[{i}]"
    return True, ""


LEN_REWARDS_PROMPT_LOCATION = "system_prompt"
LEN_REWARDS_REWARD_TYPE = "clip"


def format_prompts(
    prompts: list[str],
    tokenizer,
    target_lengths: list[int] | None = None,
    enable_thinking: bool = True,
) -> list[list[int]]:
    """
    Formats a batch of raw prompts. Relies on the default chat template of the
    LLM's tokenizer to call `apply_chat_template`. We call with
    `add_generation_prompt=True` to add the generation prompt to the beginning
    of the prompt. We also call with `enable_thinking=True` to enable thinking
    for models that support it. For example, for `Qwen/QwQ-32B` this will add an
    unclosed `</think>` tag to the beginning of the system response.

    Args:
        prompts: A list of raw prompts.
        target_lengths: A list of target lengths (will be [-1, -1, ...] if no length rewards are configured).
        len_rewards_config: A configuration for length rewards. If `None`, no length rewards are configured.
        tokenizer: Any HF tokenizer instance
        enable_thinking: Whether to enable thinking for the model. Used by the `apply_chat_template` to prepend a thinking prompt (for some models)
        tokenize: Whether to tokenize the formatted prompts. If True, returns BatchEncoding; if False (default), returns list[str].

    Returns:
        A list of formatted prompts if tokenize=False, or a BatchEncoding if tokenize=True.
    """
    # Apply length prompt additions
    if target_lengths:
        max_word = "maximally" if LEN_REWARDS_REWARD_TYPE == "clip" else ""
        if (
            LEN_REWARDS_PROMPT_LOCATION == "system_prompt"
        ):  # Add length prompt to system prompt
            messages = [
                [
                    {
                        "role": "system",
                        "content": f"Think for {max_word}{target_length} tokens before giving a response.",
                    },
                    {"role": "user", "content": prompt},
                ]
                for prompt, target_length in zip(prompts, target_lengths)
            ]
        else:  # Add length prompt to user prompt
            messages = [
                [
                    {
                        "role": "user",
                        "content": prompt
                        + f" Think for {max_word}{target_length} tokens before giving a response.",
                    }
                ]
                for prompt, target_length in zip(prompts, target_lengths)
            ]
    else:
        # No length prompt additions, just use the prompts as is
        messages = [[{"role": "user", "content": prompt}] for prompt in prompts]

    # Apply chat template
    formatted_prompts = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )

    return formatted_prompts
