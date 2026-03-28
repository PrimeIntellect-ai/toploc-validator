from typing import Optional, Tuple, TYPE_CHECKING, Dict, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from safetensors.torch import safe_open
import torch
from toploc import verify_proofs
import logging
import asyncio
import multiprocessing as mp
import time
import threading
from vllm.model_executor.model_loader.loader import _process_weights_after_loading
from toplocvalidator import env
from toplocvalidator.validation_server import ValidationStatus
from vllm.distributed.utils import get_pp_indices
from collections import Counter

if TYPE_CHECKING:
    from multiprocessing import Queue
    from multiprocessing.synchronize import Event
    from toplocvalidator.file_processing import InferenceEntry
    import vllm
    from toploc.C.csrc.poly import VerificationResult

logger = logging.getLogger("ValidationEngine")
logger.setLevel(env.TOPLOC_LOG_LEVEL)

DEFAULT_CONFIG_PATH = str(Path(__file__).parent.parent / "config" / "default.toml")


def reload_model_weights(llm: "vllm.LLM", ckpt_path: str):
    logger.info(f"Reloading model weights from {ckpt_path}")
    start_time = time.time()
    # Access the internal model from vLLM
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model

    # Load state dict
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        # Create a better weight iterator that filters out empty keys and handles prefixes
        def weights_iterator():
            for key in f.keys():
                # Skip empty keys
                if not key:
                    continue
                yield key, f.get_tensor(key)

        # Load weights
        model.load_weights(weights_iterator())

    # Process weights after loading (important for some models)
    model_config = llm.llm_engine.model_config
    device = next(model.parameters()).device
    _process_weights_after_loading(model, model_config, device)
    logger.info(f"Model weights loaded in {time.time() - start_time:.2f} seconds")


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


@dataclass
class ValidationOutput:
    """Container for validation results and synchronization."""

    status: Optional[ValidationStatus] = None
    message: Optional[str] = None
    failing_stage: Optional[int] = None
    event: Optional["Event"] = None

    def set_result(
        self,
        status: ValidationStatus,
        message: Optional[str] = None,
        failing_stage: Optional[int] = None,
    ) -> None:
        """Set the validation result and signal completion."""
        self.status = status
        self.message = message
        self.failing_stage = failing_stage
        if self.event is not None:
            self.event.set()

    def get_result(self) -> Tuple[ValidationStatus, Optional[str], Optional[int]]:
        """Get the validation result as a tuple."""
        return self.status, self.message, self.failing_stage


@dataclass
class ValidationInput:
    entries: "list[InferenceEntry]"
    intermediate_entries: "list[list[InferenceEntry]] | None" = None
    step: Optional[int] = None


def get_logits(driver_worker, chunk_states: torch.Tensor):
    model = driver_worker.model_runner.model
    chunk_states = chunk_states.to(model.lm_head.weight.device)
    chunk_logits = model.logits_processor._get_logits(chunk_states, model.lm_head, None)
    return chunk_logits


GUMBEL_BATCH_SIZE = 2**16
MAX_CHUNK_SIZE = 512


def generate_neg_gumbel_noise(
    n: int | tuple[int, int], generator: torch.Generator, device: torch.device
):
    if isinstance(n, int):
        ret = torch.empty(n, device=device)
        for i in range(0, n, GUMBEL_BATCH_SIZE):
            end = min(i + GUMBEL_BATCH_SIZE, n)
            ret[i:end].exponential_(generator=generator).log_()
    else:
        ret = torch.empty(n[0], n[1], device=device)
        for i in range(0, n[0]):
            for j in range(0, n[1], GUMBEL_BATCH_SIZE):
                end_j = min(j + GUMBEL_BATCH_SIZE, n[1])
                ret[i, j:end_j].exponential_(generator=generator).log_()
    return ret


def validate_toploc2(
    llm: "vllm.LLM",
    hidden_states: torch.Tensor,
    entry: "InferenceEntry",
    tp: int,
) -> tuple[ValidationStatus, Optional[str]]:
    num_tokens = hidden_states.shape[0]
    # Use seed from entry if available, otherwise use default
    if entry.seed is None:
        raise ValueError("Seed is required for toploc2 validation")
    if entry.temperature is None:
        raise ValueError("Temperature is required for toploc2 validation")
    seed = entry.seed
    temperature = entry.temperature
    g_cuda = torch.Generator(device="cuda").manual_seed(seed)

    model_executor = llm.llm_engine.model_executor
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    for chunk_start in range(0, num_tokens, MAX_CHUNK_SIZE):
        chunk_end = min(chunk_start + MAX_CHUNK_SIZE, num_tokens)
        chunk_hidden_states = hidden_states[chunk_start:chunk_end]

        if tp > 1:
            exec_results = model_executor._run_workers(
                get_logits,
                chunk_hidden_states,
                async_run_tensor_parallel_workers_only=False,
            )
            chunk_logits = exec_results[0]
        else:
            chunk_logits: torch.Tensor = model.logits_processor._get_logits(
                chunk_hidden_states, model.lm_head, None
            )

        chunk_logits /= temperature

        # top_logits = chunk_logits.max(dim=1).values
        neg_gumbel_noise = generate_neg_gumbel_noise(
            (chunk_logits.shape[0], chunk_logits.shape[-1]),
            g_cuda,
            chunk_logits.device,
        )
        variable = chunk_logits - neg_gumbel_noise

        variable_top1 = variable.max(dim=1).values
        variable_chosen = torch.gather(
            variable,
            1,
            torch.tensor(
                entry.output_ids[chunk_start:chunk_end],
                device=chunk_logits.device,
            ).unsqueeze(-1),
        ).squeeze(-1)

        lead = variable_top1 - variable_chosen

        if env.TOPLOC2_JUST_PRINT_LEAD_COUNT:
            lead_count = {f"{k:.2f}": v for k, v in Counter(lead.tolist()).items()}
            logger.info(f"Lead: {lead_count}")
            del chunk_logits
            torch.cuda.empty_cache()
            continue

        # This prevents blatant cheating
        if lead.max() > env.TOPLOC2_LEAD_UPPER_THRESHOLD:
            bad_point = lead.argmax()
            probs = chunk_logits[bad_point].softmax(dim=-1)
            warning = "### Instability Detected weird point\n"
            warning += f"Bad point: {bad_point}\n"
            warning += f"Top 5 probs: {probs.topk(5).values}\n"
            warning += f"Chosen prob: {probs[entry.output_ids[chunk_start + bad_point]]}\n"
            warning += f"Variable top1: {variable_top1[bad_point]}\n"
            warning += f"Variable chosen: {variable_chosen[bad_point]}\n"
            warning += f"Variable top5: {variable[bad_point].topk(5).values}\n"
            warning += f"Variable top5 indices: {variable[bad_point].topk(5).indices}\n"
            logger.warning(warning)
            if variable_chosen[bad_point] in variable[bad_point].topk(5).values and bad_point != (variable.shape[0] - 1):
                warning += "Forgiven\n"
                logger.info("Forgiven")

                if env.TOPLOC_DISCORD_WEBHOOK:
                    import requests
                    payload = {}
                    if warning:
                        payload["embeds"] = [{"description": warning}]
                    requests.post(env.TOPLOC_DISCORD_WEBHOOK, json=payload)
            else:
                return (
                    ValidationStatus.REJECTED,
                    f"Max lead of {lead.max()} > {env.TOPLOC2_LEAD_UPPER_THRESHOLD} found. {warning}",
                )
        # TODO: We dont currently cover the top_p case, so we need to forgive some of the leads
        if (
            lead > env.TOPLOC2_LEAD_THRESHOLD
        ).sum().item() > env.TOPLOC2_PER_BATCH_FORGIVENESS:
            logger.info(
                f"Too many leads above {env.TOPLOC2_LEAD_THRESHOLD}: {(lead > env.TOPLOC2_LEAD_THRESHOLD).sum().item()}"
            )

            lead_count = {f"{k:.2f}": v for k, v in Counter(lead.tolist()).items()}
            logger.info(f"Lead: {lead_count}")
            return (
                ValidationStatus.REJECTED,
                f"Too many leads above {env.TOPLOC2_LEAD_THRESHOLD}",
            )
        else:
            logger.debug(
                f"Accepted with max lead: {lead.max()} and {(lead > env.TOPLOC2_LEAD_THRESHOLD).sum().item()} leads above {env.TOPLOC2_LEAD_THRESHOLD}"
            )
        # Free memory for the next fwd
        del chunk_logits
        torch.cuda.empty_cache()

    return ValidationStatus.ACCEPTED, None


def _validation_worker(
    model_name: str,
    tp: int,
    config: ValidationConfig,
    input_queue: "Queue[Optional[ValidationInput]]",
    rid_to_output: "Dict[str, ValidationOutput]",
    model_loaded_event: "Event",
) -> None:
    """Worker process that runs the model and handles validation requests."""
    import vllm

    logger.info(f"Loading model {model_name} with kwargs {config.model_kwargs}")
    start_time = time.time()
    llm = vllm.LLM(model=model_name, tensor_parallel_size=tp, **config.model_kwargs)
    model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    saved_activations = []

    def logits_processor_hook(module, input):
        saved_activations.append(input[1])

    model.logits_processor.register_forward_pre_hook(logits_processor_hook)

    # Dynamic hook management
    current_handles = []
    current_intermediate_activations = []
    num_hidden_layers = len(model.model.layers)

    def setup_intermediate_hooks(num_stages: int) -> None:
        """Setup intermediate hooks for the given number of stages."""
        nonlocal current_handles, current_intermediate_activations

        # Clean up existing hooks
        cleanup_intermediate_hooks()

        if num_stages <= 1:
            return  # No intermediate stages needed

        # Setup new hooks and activations storage
        current_intermediate_activations = [[] for _ in range(num_stages - 1)]

        def make_intermediate_hook(activation_list: list[torch.Tensor]) -> Callable:
            """Factory function to create a hook with proper closure."""

            def hook(module: torch.nn.Module, input: Tuple[Any, torch.Tensor]) -> None:
                activation_list.append(input[1].clone())

            return hook

        for i in range(num_stages - 1):
            layer_idx = get_pp_indices(num_hidden_layers, i + 1, num_stages)[0]
            handle = model.model.layers[layer_idx].register_forward_pre_hook(
                make_intermediate_hook(current_intermediate_activations[i])
            )
            current_handles.append(handle)
            logger.info(f"Registered intermediate hook at layer: {layer_idx}")

    def cleanup_intermediate_hooks() -> None:
        """Remove all intermediate hooks and clear activation storage."""
        nonlocal current_handles, current_intermediate_activations

        for handle in current_handles:
            handle.remove()
        current_handles.clear()
        current_intermediate_activations.clear()

    def complete_validation(
        entries: "list[InferenceEntry]",
        status: ValidationStatus,
        reason: Optional[str] = None,
        failing_stage: Optional[int] = None,
    ):
        validation_output = rid_to_output[entries[0].rid]
        validation_output.set_result(status, reason, failing_stage)
        # TODO: This is kind of a hack because of the way ManagerDict works.
        # Maybe we can fix later but it works for now.
        rid_to_output[entries[0].rid] = validation_output

    logger.info(f"Model loaded in {time.time() - start_time:.2f} seconds")
    # Signal that model loading is complete
    model_loaded_event.set()
    current_step = 0

    while True:
        try:
            val_input = input_queue.get()
            if val_input is None:  # Shutdown signal
                break

            entries = val_input.entries
            step = val_input.step

            # Setup intermediate hooks based on validation input
            if (
                val_input.intermediate_entries is not None
                and len(val_input.intermediate_entries) > 0
            ):
                num_stages = (
                    len(val_input.intermediate_entries) + 1
                )  # +1 for final stage
                setup_intermediate_hooks(num_stages)
            else:
                # No intermediate entries, clean up any existing hooks
                cleanup_intermediate_hooks()

            # Load model weights for the given step
            if step is not None and step != current_step:
                if not (env.SHARDCAST_OUTPUT_DIR / f"step_{step}/stable").exists():
                    if env.REJECT_BAD_VERSIONS:
                        complete_validation(
                            entries,
                            ValidationStatus.REJECTED,
                            f"Step {step} not downloaded",
                        )
                    else:
                        complete_validation(
                            entries,
                            ValidationStatus.ACCEPTED,
                            f"Step {step} not downloaded. Skipped.",
                        )
                    continue
                reload_model_weights(
                    llm, env.SHARDCAST_OUTPUT_DIR / f"step_{step}/model.safetensors"
                )
                current_step = step

            failed = False
            for i, entry in enumerate(entries):
                # We also need to + decode_batch_size - 1 to round up.
                if (
                    len(entry.output_ids) + config.decode_batch_size - 1
                ) // config.decode_batch_size != len(entry.proofs):
                    logger.info(f"Output length: {len(entry.output_ids)}")
                    logger.info(f"Proofs length: {len(entry.proofs)}")
                    complete_validation(
                        entries,
                        ValidationStatus.REJECTED,
                        "Output length does not match number of proofs",
                    )
                    failed = True
                    break

                # Prefill
                token_input = vllm.TokensPrompt(
                    prompt_token_ids=entry.prompt_ids + entry.output_ids[:-1]
                )
                llm.generate(
                    token_input,
                    sampling_params=vllm.SamplingParams(max_tokens=1),
                    use_tqdm=env.ENABLE_VLLM_TQDM,
                )
                full_hidden_states = torch.concat(saved_activations, dim=0)
                assert (
                    full_hidden_states.shape[0]
                    == len(entry.prompt_ids) + len(entry.output_ids) - 1
                )
                hidden_states = full_hidden_states[len(entry.prompt_ids) - 1 :]
                saved_activations.clear()

                # Collect all intermediate hidden states if needed
                all_intermediate_hidden_states = []
                if val_input.intermediate_entries is not None:
                    for stage in range(len(val_input.intermediate_entries)):
                        intermediate_hidden_states = torch.concat(
                            current_intermediate_activations[stage], dim=0
                        )
                        current_intermediate_activations[stage].clear()
                        intermediate_hidden_states = intermediate_hidden_states[
                            len(entry.prompt_ids) - 1 :
                        ]
                        all_intermediate_hidden_states.append(
                            intermediate_hidden_states
                        )

                # Helper function to validate a single stage
                def validate_stage_results(
                    results: "list[VerificationResult]", stage_name: str
                ) -> Tuple[bool, Optional[str]]:
                    # HACK: Temporary forgiveness
                    if (
                        env.TOPLOC_MIN_ALLOWED_FAILURES > 0
                        or env.TOPLOC_RATIO_ALLOWED_FAILURES > 0
                    ):
                        filtered_results: "list[VerificationResult]" = []
                        allowance = max(
                            env.TOPLOC_MIN_ALLOWED_FAILURES,
                            env.TOPLOC_RATIO_ALLOWED_FAILURES * len(results),
                        )
                        bad_results: "list[VerificationResult]" = []
                        for result in results:
                            if result.exp_mismatches <= config.exp_mismatch_threshold:
                                filtered_results.append(result)
                            else:
                                bad_results.append(result)
                                allowance -= 1
                        logger.debug(
                            f"[{stage_name}] Filtered results: {len(filtered_results)}/{len(results)} ({len(filtered_results) / len(results):.2f})"
                        )
                        logger.debug(f"[{stage_name}] Bad results: {bad_results}")
                        if allowance < 0:
                            error_message = f"[{stage_name}] Too many exp mismatches: {len(bad_results)}/{len(results)}({len(bad_results) / len(results):.2f})\n"
                            error_message += f"Allowed failures: max({env.TOPLOC_MIN_ALLOWED_FAILURES}, {env.TOPLOC_RATIO_ALLOWED_FAILURES * len(results)})"
                            return False, error_message
                        if any(
                            result.mant_err_mean > config.mant_mean_threshold
                            for result in bad_results
                        ):
                            return (
                                False,
                                f"[{stage_name}] Mantissa error mean above {config.mant_mean_threshold} for {bad_results}",
                            )
                        if any(
                            result.mant_err_median > config.mant_median_threshold
                            for result in bad_results
                        ):
                            return (
                                False,
                                f"[{stage_name}] Mantissa error median above {config.mant_median_threshold} for {bad_results}",
                            )
                        results = filtered_results

                    # Check toploc proofs
                    for result in results:
                        if result.exp_mismatches > config.exp_mismatch_threshold:
                            logger.info(f"[{stage_name}] Results: {results}")
                            return (
                                False,
                                f"[{stage_name}] Exp mismatch above {config.exp_mismatch_threshold}",
                            )
                        if result.mant_err_mean > config.mant_mean_threshold:
                            logger.info(f"[{stage_name}] Results: {results}")
                            return (
                                False,
                                f"[{stage_name}] Mantissa error mean above {config.mant_mean_threshold}",
                            )
                        if result.mant_err_median > config.mant_median_threshold:
                            logger.info(f"[{stage_name}] Results: {results}")
                            return (
                                False,
                                f"[{stage_name}] Mantissa error median above {config.mant_median_threshold}",
                            )

                    logger.debug(
                        f"[{stage_name}] [Passed] Exp mismatch: {result.exp_mismatches} Mantissa error mean: {result.mant_err_mean:.2f} Mantissa error median: {result.mant_err_median:.2f}"
                    )
                    return True, None

                # First validate the final stage
                results = verify_proofs(
                    hidden_states,
                    entry.proofs,
                    decode_batching_size=config.decode_batch_size,
                    topk=config.topk,
                    skip_prefill=True,
                )

                final_passed, final_message = validate_stage_results(results, "Final")

                if val_input.intermediate_entries is None:
                    # No intermediate entries, just return final result
                    if not final_passed:
                        complete_validation(
                            entries, ValidationStatus.REJECTED, final_message
                        )
                        failed = True
                        break
                else:
                    # We have intermediate entries - need to check them
                    if final_passed:
                        # Final stage passed, all good
                        logger.debug("Final stage passed, accepting all")
                    else:
                        # Final stage failed, check intermediate stages backwards
                        failing_stage_index = len(
                            val_input.intermediate_entries
                        )  # Start with final stage

                        # Check each intermediate stage from last to first
                        for stage_idx in range(
                            len(all_intermediate_hidden_states) - 1, -1, -1
                        ):
                            intermediate_results = verify_proofs(
                                all_intermediate_hidden_states[stage_idx],
                                val_input.intermediate_entries[stage_idx][i].proofs,
                                decode_batching_size=config.decode_batch_size,
                                topk=config.topk,
                                skip_prefill=True,
                            )

                            stage_passed, stage_message = validate_stage_results(
                                intermediate_results, f"Intermediate-{stage_idx}"
                            )

                            if not stage_passed:
                                # This stage also fails, keep checking earlier stages
                                failing_stage_index = stage_idx
                                final_message = stage_message
                            else:
                                # This stage passes, so the failure is after this stage
                                break

                        logger.info(
                            f"Validation failed at stage {failing_stage_index}: {final_message}"
                        )
                        complete_validation(
                            entries,
                            ValidationStatus.REJECTED,
                            final_message,
                            failing_stage_index,
                        )
                        failed = True
                        break

                # Check toploc2
                if not env.SKIP_TOPLOC2_CHECK:
                    hidden_states = full_hidden_states[len(entry.prompt_ids) - 1 :]
                    if (
                        val_input.intermediate_entries is not None
                        and len(val_input.intermediate_entries) > 0
                    ):
                        status, message = ValidationStatus.ACCEPTED, None
                    else:
                        status, message = validate_toploc2(
                            llm, hidden_states, entry, tp
                        )
                    if status != ValidationStatus.ACCEPTED:
                        complete_validation(entries, status, message)
                        failed = True
                        break
                if failed:
                    break
            if not failed:
                complete_validation(entries, ValidationStatus.ACCEPTED)

        except Exception as e:
            # Note: We include the traceback to make it easier to debug and repr to make it easier to debug.
            import traceback

            traceback.print_exc()
            complete_validation(
                entries,
                ValidationStatus.CRASHED,
                f"Validation error: {repr(e)} {str(e)}",
            )


# This is essentially a wrapper around the validation worker process to make validate_entry awaitable by the main event loop.
class ValidationEngine:
    def __init__(
        self, model_name_or_path: str, tp: int = 1, config_path: Optional[str] = None
    ):
        """Initialize validation engine.

        Args:
            model_name_or_path: Path or name of the model to load
            config_path: Optional path to custom config file. If None, uses default config.
            **kwargs: Additional arguments passed to AutoModelForCausalLM.from_pretrained()
        """
        self.manager = mp.Manager()
        self.input_queue: "Queue[Optional[ValidationInput]]" = mp.Queue()
        self.rid_to_output: "Dict[str, ValidationOutput]" = self.manager.dict()
        self.model_loaded_event = self.manager.Event()
        self.config = ValidationConfig.from_toml(config_path)
        self.model_name_or_path = model_name_or_path
        self.tp = tp
        self.active_validations: Dict[str, float] = {}  # rid -> start_time
        self.active_validations_lock = threading.Lock()
        self.monitor_thread = None
        self.stop_monitoring = False
        self.worker = None
        self.start()

    def is_model_loaded(self) -> bool:
        """Check if the model has finished loading."""
        return self.model_loaded_event.is_set()

    def start(self):
        # Start the worker process
        self.worker = mp.Process(
            target=_validation_worker,
            args=(
                self.model_name_or_path,
                self.tp,
                self.config,
                self.input_queue,
                self.rid_to_output,
                self.model_loaded_event,
            ),
        )
        self.worker.start()

        # Start the monitoring thread
        self.stop_monitoring = False
        self.monitor_thread = threading.Thread(target=self._monitor_timeouts)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()

    def _monitor_timeouts(self) -> None:
        """Monitor active validations for timeouts and restart worker if needed."""
        while not self.stop_monitoring:
            try:
                current_time = time.time()
                timed_out_rids = []

                with self.active_validations_lock:
                    for rid, start_time in self.active_validations.items():
                        if current_time - start_time > env.VALIDATION_TIMEOUT:
                            logger.warning(
                                f"Validation {rid} has been running for "
                                f"{current_time - start_time:.1f}s, exceeding timeout "
                                f"of {env.VALIDATION_TIMEOUT}s"
                            )
                            timed_out_rids.append(rid)

                if timed_out_rids:
                    logger.error(
                        f"Detected {len(timed_out_rids)} timed out validations. "
                        f"Restarting worker process..."
                    )
                    self._restart_worker(timed_out_rids)

                # Check every 5 seconds
                time.sleep(5)

            except Exception as e:
                logger.error(f"Error in timeout monitor: {e}")
                time.sleep(5)

    def _restart_worker(self, timed_out_rids: list[str]) -> None:
        """Restart the worker process and mark timed out validations as crashed."""
        try:
            # Mark all timed out validations as crashed
            for rid in timed_out_rids:
                if rid in self.rid_to_output:
                    validation_output = ValidationOutput(event=self.manager.Event())
                    validation_output.set_result(
                        ValidationStatus.CRASHED,
                        f"Validation timed out after {env.VALIDATION_TIMEOUT}s",
                    )
                    self.rid_to_output[rid] = validation_output

                with self.active_validations_lock:
                    self.active_validations.pop(rid, None)

            # Kill the existing worker process
            if self.worker and self.worker.is_alive():
                logger.info("Terminating stuck worker process...")
                self.worker.terminate()
                self.worker.join(timeout=10)

                # If still alive, force kill
                if self.worker.is_alive():
                    logger.warning("Worker didn't terminate gracefully, killing...")
                    self.worker.kill()
                    self.worker.join()

            # Clear the model loaded event since we're restarting
            self.model_loaded_event.clear()

            # Start a new worker process
            logger.info("Starting new worker process...")
            self.worker = mp.Process(
                target=_validation_worker,
                args=(
                    self.model_name_or_path,
                    self.tp,
                    self.config,
                    self.input_queue,
                    self.rid_to_output,
                    self.model_loaded_event,
                ),
            )
            self.worker.start()

            logger.info("Worker process restarted successfully")

        except Exception as e:
            logger.error(f"Error restarting worker: {e}")
            import traceback

            traceback.print_exc()

    async def validate_entries(
        self, entries: "list[InferenceEntry]", step: Optional[int] = None
    ) -> Tuple[ValidationStatus, Optional[str]]:
        """Validate an inference entry asynchronously.

        Args:
            entry: The inference entry to validate

        Returns:
            Tuple of (validation_status, error_message)
        """
        loop = asyncio.get_event_loop()
        # Send entry to worker process
        # Note: We use the first entry's rid to coordinate the validation of all entries.
        # Probably better to refactor rid to an entries object but this works for now.
        validation_output = ValidationOutput(event=self.manager.Event())
        self.rid_to_output[entries[0].rid] = validation_output

        # Track the start time of this validation
        with self.active_validations_lock:
            self.active_validations[entries[0].rid] = time.time()

        start_time = time.time()
        await loop.run_in_executor(
            None, self.input_queue.put, ValidationInput(entries, None, step)
        )
        # Get result from worker process
        await loop.run_in_executor(None, validation_output.event.wait)
        logger.info(f"Validation time: {time.time() - start_time:.2f} seconds")

        # Remove from active validations
        with self.active_validations_lock:
            self.active_validations.pop(entries[0].rid, None)

        # TODO: This is kind of a hack because of the way ManagerDict works.
        # Maybe we can fix later but it works for now.
        validation_output = self.rid_to_output[entries[0].rid]
        result = validation_output.get_result()
        del self.rid_to_output[entries[0].rid]
        # Return only status and message for backward compatibility
        return result[0], result[1]

    async def validate_grouped_entries(
        self,
        main_entries: "list[InferenceEntry]",
        intermediate_entries: "list[list[InferenceEntry]]",
        step: Optional[int] = None,
    ) -> Tuple[ValidationStatus, Optional[str], Optional[int]]:
        """Validate grouped entries and return which stage failed.

        Returns:
            Tuple of (validation_status, error_message, failing_stage_index)
            failing_stage_index is None if accepted, or 0 to len(intermediate_entries) if rejected
            where len(intermediate_entries) means the final stage failed.
        """
        if step is not None:
            raise NotImplementedError("Step is not supported for grouped entries yet")

        loop = asyncio.get_event_loop()
        validation_output = ValidationOutput(event=self.manager.Event())
        self.rid_to_output[main_entries[0].rid] = validation_output

        # Track the start time of this validation
        with self.active_validations_lock:
            self.active_validations[main_entries[0].rid] = time.time()

        start_time = time.time()
        await loop.run_in_executor(
            None,
            self.input_queue.put,
            ValidationInput(main_entries, intermediate_entries, step),
        )
        # Get result from worker process
        await loop.run_in_executor(None, validation_output.event.wait)
        logger.info(f"Validation time: {time.time() - start_time:.2f} seconds")

        # Remove from active validations
        with self.active_validations_lock:
            self.active_validations.pop(main_entries[0].rid, None)

        # TODO: This is kind of a hack because of the way ManagerDict works.
        # Maybe we can fix later but it works for now.
        validation_output = self.rid_to_output[main_entries[0].rid]
        result = validation_output.get_result()
        del self.rid_to_output[main_entries[0].rid]
        return result

    def stop(self):
        # Stop the monitoring thread
        self.stop_monitoring = True
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=10)

        # Stop the worker process
        if self.worker:
            self.input_queue.put(None)
            self.worker.join()
            self.worker = None

    def __del__(self):
        """Cleanup worker process on deletion."""
        if hasattr(self, "stop_monitoring"):
            self.stop_monitoring = True
        if (
            hasattr(self, "monitor_thread")
            and self.monitor_thread
            and self.monitor_thread.is_alive()
        ):
            self.monitor_thread.join(timeout=10)
        if hasattr(self, "worker") and self.worker is not None:
            self.input_queue.put(None)  # Send shutdown signal
            self.worker.join()
