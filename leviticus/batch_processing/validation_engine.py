import torch
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM
from toploc import verify_proofs
from leviticus.file_processing import InferenceEntry
import logging

logger = logging.getLogger("ValidationEngine")

DECODE_BATCH_SIZE = 32
TOPK = 128
EXP_MISMATCH_THRESHOLD = 128 - 90
MANT_MEAN_THRESHOLD = 10
MANT_MEDIAN_THRESHOLD = 8


class ValidationEngine:
    def __init__(self, model_name_or_path: str, **kwargs):
        self._causal_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **kwargs
        ).to("cuda", dtype=torch.bfloat16)
        self.model = self._causal_model.model
        self.lm_head = self._causal_model.lm_head

    @torch.inference_mode()
    def validate_entry(self, entry: InferenceEntry) -> Tuple[bool, Optional[str]]:
        # We need to -1 because the last token has no hidden state.
        # We also need to + DECODE_BATCH_SIZE - 1 to round up.
        if (len(entry.output_ids) + DECODE_BATCH_SIZE - 2) // DECODE_BATCH_SIZE != len(
            entry.proofs
        ):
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
            decode_batching_size=DECODE_BATCH_SIZE,
            topk=TOPK,
            skip_prefill=True,
        )

        # Check toploc proofs
        for result in results:
            if result.exp_mismatches > EXP_MISMATCH_THRESHOLD:
                return False, f"Exp mismatch above {EXP_MISMATCH_THRESHOLD}"
            if result.mant_err_mean > MANT_MEAN_THRESHOLD:
                return False, f"Mantissa error mean above {MANT_MEAN_THRESHOLD}"
            if result.mant_err_median > MANT_MEDIAN_THRESHOLD:
                return False, f"Mantissa error median above {MANT_MEDIAN_THRESHOLD}"

        logger.info(
            f"Exp mismatch: {result.exp_mismatches} Mantissa error mean: {result.mant_err_mean:.2f} Mantissa error median: {result.mant_err_median:.2f}"
        )
        # Check logits
        logits = self.lm_head(hidden_states)
        probs = torch.softmax(logits, dim=-1)  # noqa
        # for i, prob in zip(entry.output_ids[1:], probs):
        #     print(i, prob[i])

        return True, None
