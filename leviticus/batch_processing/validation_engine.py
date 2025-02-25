import torch
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM
from toploc.C.csrc.utils import get_fp_parts
from leviticus.file_processing import InferenceEntry
from statistics import mean, median
import logging

logger = logging.getLogger("ValidationEngine")

DECODE_BATCH_SIZE = 32
TOPK = 128
EXP_INTERSECTION_THRESHOLD = 90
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

        # Check toploc proofs
        for proof, chunk in zip(entry.proofs, hidden_states.split(DECODE_BATCH_SIZE)):
            chunk = chunk.view(-1).cpu()
            topk_indices = chunk.abs().topk(k=TOPK).indices.tolist()
            topk_values = chunk[topk_indices]

            proof_topk_values = torch.tensor(
                [proof(i) for i in topk_indices], dtype=torch.uint16
            ).view(dtype=torch.bfloat16)
            exps, mants = get_fp_parts(proof_topk_values)
            proof_exps, proof_mants = get_fp_parts(topk_values)

            exp_intersections = [i == j for i, j in zip(exps, proof_exps)]
            if sum(exp_intersections) < 90:
                return False, f"Exp intersection below {EXP_INTERSECTION_THRESHOLD}"

            mant_errs = [
                abs(i - j)
                for i, j, k in zip(mants, proof_mants, exp_intersections)
                if k
            ]
            if mean(mant_errs) > MANT_MEAN_THRESHOLD:
                return False, f"Mantissa error mean above {MANT_MEAN_THRESHOLD}"
            if median(mant_errs) > MANT_MEDIAN_THRESHOLD:
                return False, f"Mantissa error median above {MANT_MEDIAN_THRESHOLD}"

        logger.info(
            f"Exp intersection: {sum(exp_intersections)} Mantissa error mean: {mean(mant_errs):.2f} Mantissa error median: {median(mant_errs):.2f}"
        )
        # Check logits
        logits = self.lm_head(hidden_states)
        probs = torch.softmax(logits, dim=-1)  # noqa
        # for i, prob in zip(entry.output_ids[1:], probs):
        #     print(i, prob[i])

        return True, None
