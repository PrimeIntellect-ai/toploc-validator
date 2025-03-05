import torch
from typing import Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import tomllib
from transformers import AutoModelForCausalLM
from toploc import verify_proofs
from leviticus.file_processing import InferenceEntry
import logging
import asyncio
import multiprocessing as mp
from multiprocessing import Process, Queue

logger = logging.getLogger("ValidationEngine")

DEFAULT_CONFIG_PATH = str(Path(__file__).parent.parent / "config" / "default.toml")


@dataclass
class ValidationConfig:
    """Configuration for validation parameters."""

    decode_batch_size: int = 32
    topk: int = 128
    exp_mismatch_threshold: int = 38
    mant_mean_threshold: int = 10
    mant_median_threshold: int = 8
    sampling_rate: float = 1.0

    @classmethod
    def from_toml(cls, config_path: Optional[str] = None) -> "ValidationConfig":
        """Load validation configuration from TOML file.

        Args:
            config_path: Optional path to custom config file. If None, uses default config.

        Returns:
            ValidationConfig object containing validation parameters.
        """
        if config_path is None:
            config_path = DEFAULT_CONFIG_PATH

        with open(config_path, "rb") as f:
            config = tomllib.load(f)
        return cls(**config["validation"])


def _validation_worker(
    model_name: str,
    config_path: Optional[str],
    input_queue: Queue,
    output_queue: Queue,
    **kwargs,
) -> None:
    """Worker process that runs the model and handles validation requests."""
    # Initialize model once
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(
        "cuda", dtype=torch.bfloat16
    )
    config = ValidationConfig.from_toml(config_path)

    while True:
        try:
            entry = input_queue.get()
            import time

            time.sleep(2)
            if entry is None:  # Shutdown signal
                break

            with torch.inference_mode():
                # We need to -1 because the last token has no hidden state.
                if (
                    len(entry.output_ids) + config.decode_batch_size - 2
                ) // config.decode_batch_size != len(entry.proofs):
                    output_queue.put(
                        (False, "Output length does not match number of proofs")
                    )
                    continue

                # Prefill
                prefill_input = torch.tensor(
                    entry.prompt_ids + entry.output_ids[:-1],
                    dtype=torch.long,
                    device=model.device,
                ).unsqueeze(0)
                hidden_states: torch.Tensor = model.model(prefill_input)[0][
                    0, len(entry.prompt_ids) :
                ]

                results = verify_proofs(
                    hidden_states,
                    entry.proofs,
                    decode_batching_size=config.decode_batch_size,
                    topk=config.topk,
                    skip_prefill=True,
                )

                # Check toploc proofs
                for result in results:
                    if result.exp_mismatches > config.exp_mismatch_threshold:
                        output_queue.put(
                            (
                                False,
                                f"Exp mismatch above {config.exp_mismatch_threshold}",
                            )
                        )
                        break
                    if result.mant_err_mean > config.mant_mean_threshold:
                        output_queue.put(
                            (
                                False,
                                f"Mantissa error mean above {config.mant_mean_threshold}",
                            )
                        )
                        break
                    if result.mant_err_median > config.mant_median_threshold:
                        output_queue.put(
                            (
                                False,
                                f"Mantissa error median above {config.mant_median_threshold}",
                            )
                        )
                        break
                else:
                    logger.info(
                        f"Exp mismatch: {result.exp_mismatches} Mantissa error mean: {result.mant_err_mean:.2f} Mantissa error median: {result.mant_err_median:.2f}"
                    )

                    # Check logits
                    logits = model.lm_head(hidden_states)
                    probs = torch.softmax(logits, dim=-1)  # noqa
                    output_queue.put((True, None))

        except Exception as e:
            output_queue.put((False, f"Validation error: {str(e)}"))


class ValidationEngine:
    def __init__(
        self, model_name_or_path: str, config_path: Optional[str] = None, **kwargs
    ):
        """Initialize validation engine.

        Args:
            model_name_or_path: Path or name of the model to load
            config_path: Optional path to custom config file. If None, uses default config.
            **kwargs: Additional arguments passed to AutoModelForCausalLM.from_pretrained()
        """
        self.input_queue: Queue = mp.Queue()
        self.output_queue: Queue = mp.Queue()
        self.config = ValidationConfig.from_toml(config_path)

        # Start the worker process
        self.worker = Process(
            target=_validation_worker,
            args=(model_name_or_path, config_path, self.input_queue, self.output_queue),
            kwargs=kwargs,
        )
        self.worker.start()

    async def validate_entry(self, entry: InferenceEntry) -> Tuple[bool, Optional[str]]:
        """Validate an inference entry asynchronously.

        Args:
            entry: The inference entry to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        loop = asyncio.get_event_loop()
        # Send entry to worker process
        await loop.run_in_executor(None, self.input_queue.put, entry)
        # Get result from worker process
        result = await loop.run_in_executor(None, self.output_queue.get)
        return result

    def __del__(self):
        """Cleanup worker process on deletion."""
        if hasattr(self, "worker"):
            self.input_queue.put(None)  # Send shutdown signal
            self.worker.join()
