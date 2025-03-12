from typing import Optional, Tuple, TYPE_CHECKING, Dict, Any
from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from toploc import verify_proofs
import logging
import asyncio
import multiprocessing as mp
import time

if TYPE_CHECKING:
    from multiprocessing import Queue
    from multiprocessing.synchronize import Event
    from leviticus.file_processing import InferenceEntry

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
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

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
        return cls(**config["validation"], model_kwargs=config["model"])


def _validation_worker(
    model_name: str,
    config: ValidationConfig,
    input_queue: "Queue[Optional[InferenceEntry]]",
    rid_to_output: Dict[str, Tuple[bool, Optional[str]]],
    rid_to_event: "Dict[str, Event]",
) -> None:
    """Worker process that runs the model and handles validation requests."""
    import vllm
    logger.info(f"Loading model {model_name} with kwargs {config.model_kwargs}")
    start_time = time.time()
    llm = vllm.LLM(model=model_name, **config.model_kwargs)
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    saved_activations = []
    def logits_processor_hook(module, input):
        saved_activations.append(input[1])
    model.logits_processor.register_forward_pre_hook(logits_processor_hook)
    logger.info(f"Model loaded in {time.time() - start_time:.2f} seconds")

    while True:
        try:
            entry = input_queue.get()
            if entry is None:  # Shutdown signal
                break

            # We need to -1 because the last token has no hidden state.
            # We also need to + decode_batch_size - 1 to round up.
            if (
                len(entry.output_ids) + config.decode_batch_size - 2
            ) // config.decode_batch_size != len(entry.proofs):
                rid_to_output[entry.rid] = (
                    False,
                    "Output length does not match number of proofs",
                )
                rid_to_event[entry.rid].set()
                continue

            # Prefill
            #prefill_input = torch.tensor(
                #entry.prompt_ids + entry.output_ids[:-1],
                #dtype=torch.long,
                #device=model.device,
            #).unsqueeze(0)
            token_input = vllm.TokensPrompt(prompt_token_ids=entry.prompt_ids + entry.output_ids[:-1])
            llm.generate(token_input, sampling_params=vllm.SamplingParams(max_tokens=1))
            assert len(saved_activations) == 1
            hidden_states = saved_activations[0][len(entry.prompt_ids) :]
            saved_activations.clear()
            print(hidden_states.shape)
            #hidden_states: torch.Tensor = model.model(token_input)[0][
            #    0, len(entry.prompt_ids) :
            #]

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
                    rid_to_output[entry.rid] = (
                        False,
                        f"Exp mismatch above {config.exp_mismatch_threshold}",
                    )
                    rid_to_event[entry.rid].set()
                    break
                if result.mant_err_mean > config.mant_mean_threshold:
                    rid_to_output[entry.rid] = (
                        False,
                        f"Mantissa error mean above {config.mant_mean_threshold}",
                    )
                    rid_to_event[entry.rid].set()
                    break
                if result.mant_err_median > config.mant_median_threshold:
                    rid_to_output[entry.rid] = (
                        False,
                        f"Mantissa error median above {config.mant_median_threshold}",
                    )
                    rid_to_event[entry.rid].set()
                    break
            else:
                logger.info(
                    f"[Passed] Exp mismatch: {result.exp_mismatches} Mantissa error mean: {result.mant_err_mean:.2f} Mantissa error median: {result.mant_err_median:.2f}"
                )

                # Check logits
                # logits = model.lm_head(hidden_states)
                # probs = torch.softmax(logits, dim=-1)  # noqa
                rid_to_output[entry.rid] = (True, None)
                rid_to_event[entry.rid].set()

        except Exception as e:
            rid_to_output[entry.rid] = (
                False,
                f"Validation error: {str(e)}",
            )
            rid_to_event[entry.rid].set()


# This is essentially a wrapper around the validation worker process to make validate_entry awaitable by the main event loop.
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
        self.manager = mp.Manager()
        self.input_queue: "Queue[Optional[InferenceEntry]]" = mp.Queue()
        self.rid_to_output: Dict[str, Tuple[bool, Optional[str]]] = self.manager.dict()
        self.rid_to_event: "Dict[str, Event]" = self.manager.dict()
        self.config = ValidationConfig.from_toml(config_path)
        self.model_name_or_path = model_name_or_path
        self.model_kwargs = kwargs
        self.start()

    def start(self):
        # Start the worker process
        self.worker = mp.Process(
            target=_validation_worker,
            args=(
                self.model_name_or_path,
                self.config,
                self.input_queue,
                self.rid_to_output,
                self.rid_to_event,
            ),
            kwargs=self.model_kwargs,
        )
        self.worker.start()

    async def validate_entry(
        self, entry: "InferenceEntry"
    ) -> Tuple[bool, Optional[str]]:
        """Validate an inference entry asynchronously.

        Args:
            entry: The inference entry to validate

        Returns:
            Tuple of (is_valid, error_message)
        """
        loop = asyncio.get_event_loop()
        # Send entry to worker process
        self.rid_to_event[entry.rid] = self.manager.Event()
        start_time = time.time()
        await loop.run_in_executor(None, self.input_queue.put, entry)
        # Get result from worker process
        await loop.run_in_executor(None, self.rid_to_event[entry.rid].wait)
        logger.info(f"Validation time: {time.time() - start_time:.2f} seconds")
        result = self.rid_to_output[entry.rid]
        del self.rid_to_event[entry.rid]
        del self.rid_to_output[entry.rid]
        return result

    def stop(self):
        self.input_queue.put(None)
        self.worker.join()
        self.worker = None

    def __del__(self):
        """Cleanup worker process on deletion."""
        if hasattr(self, "worker") and self.worker is not None:
            self.input_queue.put(None)  # Send shutdown signal
            self.worker.join()
