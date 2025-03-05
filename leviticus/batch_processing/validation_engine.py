import torch
from typing import Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import tomllib
from transformers import AutoModelForCausalLM
from toploc import verify_proofs
from leviticus.file_processing import InferenceEntry
import logging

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
        self._causal_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **kwargs
        ).to("cuda", dtype=torch.bfloat16)
        self.model = self._causal_model.model
        self.lm_head = self._causal_model.lm_head

        # Load config
        self.config = ValidationConfig.from_toml(config_path)

    @torch.inference_mode()
    def validate_entry(self, entry: InferenceEntry) -> Tuple[bool, Optional[str]]:
        # We need to -1 because the last token has no hidden state.
        # We also need to + decode_batch_size - 1 to round up.
        if (
            len(entry.output_ids) + self.config.decode_batch_size - 2
        ) // self.config.decode_batch_size != len(entry.proofs):
            return False, "Output length does not match number of proofs"

        # Prefill
        prefill_input = torch.tensor(
            entry.prompt_ids + entry.output_ids[:-1],
            dtype=torch.long,
            device=self.model.device,
        ).unsqueeze(0)
        hidden_states: torch.Tensor = self.model(prefill_input)[0][
            0, len(entry.prompt_ids) :
        ]

        results = verify_proofs(
            hidden_states,
            entry.proofs,
            decode_batching_size=self.config.decode_batch_size,
            topk=self.config.topk,
            skip_prefill=True,
        )

        # Check toploc proofs
        for result in results:
            if result.exp_mismatches > self.config.exp_mismatch_threshold:
                return False, f"Exp mismatch above {self.config.exp_mismatch_threshold}"
            if result.mant_err_mean > self.config.mant_mean_threshold:
                return (
                    False,
                    f"Mantissa error mean above {self.config.mant_mean_threshold}",
                )
            if result.mant_err_median > self.config.mant_median_threshold:
                return (
                    False,
                    f"Mantissa error median above {self.config.mant_median_threshold}",
                )

        # Note (Jack): This is actually just the last one.
        # Printing all of them is too verbose.
        logger.info(
            f"Exp mismatch: {result.exp_mismatches} Mantissa error mean: {result.mant_err_mean:.2f} Mantissa error median: {result.mant_err_median:.2f}"
        )
        # Check logits
        logits = self.lm_head(hidden_states)
        probs = torch.softmax(logits, dim=-1)  # noqa
        # for i, prob in zip(entry.output_ids[1:], probs):
        #     print(i, prob[i])

        return True, None
