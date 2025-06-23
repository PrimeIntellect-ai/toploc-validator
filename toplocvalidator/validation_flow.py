"""Functions that process files and groups of files.

1. Retrieve file(s) from remote
2. Check sha(s)
3. Check file schema(s)
4. Extract InferenceEntries from file(s)
5. Validate InferenceEntries
6. Cleanup temp resource
7. Return ValidationState
"""

import os
import logging
from pathlib import Path
import asyncio
from google.api_core.exceptions import GoogleAPICallError
import random
import math

from toploc.utils import sha256sum
from toplocvalidator import env
from toplocvalidator.parquet_stuff import load_parquet_other_checks
from toplocvalidator.validation_server import ValidationStatus, ValidationState
from toplocvalidator.batch_processing.validation_engine import ValidationEngine
from toplocvalidator.file_retrieval.gcp import GcpBucket
from toplocvalidator.file_processing import batch_from_file, InferenceEntry
from toplocvalidator.validation.data_sampling import check_input_ids
from toplocvalidator.datamodels import GroupValidationRequest
from toplocvalidator.file_processing.work_counting import (
    get_inference_input_output_flops,
)
from toplocvalidator.validation.parquet import validate_schema_pa_file

logger = logging.getLogger(__name__)


# TODO: Maybe move this to the file_retrieval.gcp.py file
def _get_message(exception: GoogleAPICallError | Exception) -> str:
    try:
        if isinstance(exception, GoogleAPICallError):
            return " ".join(exception.message.split(" ")[2:])
        else:
            return str(exception)
    except Exception:
        return str(exception)


def _get_sampling_n_and_dataset_name(filepath: str) -> tuple[int, str]:
    p_filepath = Path(filepath)
    return int(p_filepath.stem.split("-")[0]), str(p_filepath.parent)


async def process_file(
    engine: ValidationEngine,
    gcp_bucket: GcpBucket,
    filepath: str,
    sha: str,
) -> ValidationState:
    """
    1. Retrieve file from remote
    2. Check sha
    3. Check file schema
    4. Extract InferenceEntries from file
    5. Validate InferenceEntries
    6. Cleanup temp resource
    7. Return ValidationState
    """
    if env.DEBUG_ALWAYS_ACCEPT:
        return ValidationState(status=ValidationStatus.ACCEPTED, reason="Debug mode")
    try:
        # Retrieve file
        pull_result = await gcp_bucket.pull_async(filepath, env.TMP_DIR / filepath)
        # TODO: Use more specific exceptions
        if pull_result is not None:
            return ValidationState(
                status=ValidationStatus.MISSING,
                reason=_get_message(pull_result),
            )

        # Check sha
        if not env.SKIP_FILESHA_CHECK:
            sha_from_file = sha256sum(env.TMP_DIR / filepath)
            if sha_from_file != sha:
                logger.info(
                    f"File {filepath} has sha {sha_from_file}, but {sha} was given"
                )
                return ValidationState(
                    status=ValidationStatus.REJECTED,
                    reason=f"File {filepath} has incorrect file sha ({sha} given)",
                )

        # Check parquet schema
        if filepath.endswith(".parquet"):
            if not validate_schema_pa_file(env.TMP_DIR / filepath):
                return ValidationState(
                    status=ValidationStatus.REJECTED,
                    reason=f"File {filepath} has incorrect parquet schema",
                )
            if not load_parquet_other_checks(env.TMP_DIR / filepath):
                return ValidationState(
                    status=ValidationStatus.REJECTED,
                    reason=f"File {filepath} has incorrect parquet schema",
                )

        # Get InferenceEntries
        try:
            inference_entries = batch_from_file(
                env.TMP_DIR / filepath, sampling_rate=env.TOPLOC_SAMPLING_RATE
            )
        except ValueError as e:
            return ValidationState(
                status=ValidationStatus.CRASHED,
                reason=str(e),
            )

        # Validate batch
        if env.USE_STEP_RELOAD:
            step = int(filepath.split("/")[-2].split("_")[-1])
            if step is None:
                raise ValueError(f"Step not found in filepath: {filepath}")
            # TODO: We cant go back to 0 atm
            step = max(step - env.ASYNC_LEVEL, 0)
        else:
            step = None

        validity, message = await engine.validate_entries(inference_entries, step)
        if validity == ValidationStatus.REJECTED:
            logger.info(f"Rejecting file {filepath} because of {message}")
            return ValidationState(
                status=ValidationStatus.REJECTED,
                reason=message,
            )
        elif validity == ValidationStatus.CRASHED:
            logger.error(f"Error validating file {filepath}: {message}")
            return ValidationState(
                status=ValidationStatus.CRASHED,
                reason=message,
            )
        else:
            logger.info(f"Accepting file {filepath}")
            return ValidationState(
                status=ValidationStatus.ACCEPTED, sample_count=len(inference_entries)
            )
    except Exception as e:
        logger.error(f"Error validating file {filepath}: {e}")
        return ValidationState(
            status=ValidationStatus.CRASHED,
            reason=str(e),
        )
    finally:
        try:
            os.remove(env.TMP_DIR / filepath)
        except Exception:
            pass


async def process_group_files(
    engine: ValidationEngine,
    gcp_bucket: GcpBucket,
    filepaths: list[str],
    file_data: GroupValidationRequest,
) -> ValidationState:
    """Validate a group of files.
    1. Retrieve files
    2. Check shas
    3. Check file schemas
    4. Extract InferenceEntries from files
    5. Validate InferenceEntries with backwards checking
    6. Cleanup temp resource
    7. Return ValidationState
    """
    if env.DEBUG_ALWAYS_ACCEPT:
        return ValidationState(status=ValidationStatus.ACCEPTED, reason="Debug mode")
    try:
        # Retrieve files
        pull_tasks = [
            gcp_bucket.pull_async(filepath, env.TMP_DIR / filepath)
            for filepath in filepaths
        ]
        pull_results = await asyncio.gather(*pull_tasks)
        for filepath, pull_result in zip(filepaths, pull_results):
            if pull_result is not None:
                return ValidationState(
                    status=ValidationStatus.MISSING,
                    reason=f"Error pulling {filepath}: {_get_message(pull_result)}",
                )

        # Check shas
        if not env.SKIP_FILESHA_CHECK:
            # TODO: Parallelize and async so we dont block
            for i, filepath, sha in zip(
                range(len(filepaths)), filepaths, file_data.file_shas
            ):
                sha_from_file = sha256sum(env.TMP_DIR / filepath)
                if sha_from_file != sha:
                    logger.info(
                        f"File {filepath} has sha {sha_from_file}, but {sha} was given"
                    )
                    return ValidationState(
                        status=ValidationStatus.REJECTED,
                        reason=f"File {filepath} has incorrect file sha ({sha} given)",
                        failing_indices=[i],
                    )

        if not env.SKIP_PARQUET_SCHEMA_CHECK:
            for filepath in filepaths:
                if not validate_schema_pa_file(env.TMP_DIR / filepath):
                    return ValidationState(
                        status=ValidationStatus.REJECTED,
                        reason=f"File {filepath} has incorrect parquet schema",
                    )

        # Get InferenceEntries from final file
        try:
            # Load ALL entries for accurate work counting (no sampling)
            all_final_entries = batch_from_file(
                env.TMP_DIR / filepaths[-1], sampling_rate=1.0
            )

            # Determine which indices to sample (same indices for all files)
            if env.TOPLOC_SAMPLING_RATE < 1.0:
                num_entries = len(all_final_entries)
                num_to_sample = int(math.ceil(num_entries * env.TOPLOC_SAMPLING_RATE))
                # Generate random indices to sample
                sampled_indices = sorted(
                    random.sample(range(num_entries), num_to_sample)
                )
                # Create sampled subset using the indices
                final_entries = [all_final_entries[i] for i in sampled_indices]
            else:
                sampled_indices = None
                final_entries = all_final_entries
        except Exception as e:
            return ValidationState(
                status=ValidationStatus.CRASHED,
                reason=str(e),
                failing_indices=[len(filepaths) - 1],
            )

        # Calculate flop counts based on ALL entries for accurate work counting
        flop_counts = [
            get_inference_input_output_flops(
                engine.model_name_or_path,
                len(entry.prompt_ids),
                len(entry.output_ids),
            )
            for entry in all_final_entries
        ]
        input_flops = sum(i[0] for i in flop_counts)
        output_flops = sum(i[1] for i in flop_counts)
        logger.info(f"Input flops: {input_flops}, Output flops: {output_flops}")

        # Load all intermediate entries
        intermediate_entries_list: list[list["InferenceEntry"]] = []
        for i, filepath in enumerate(filepaths[:-1]):
            try:
                # Load ALL entries for accurate representation (no sampling)
                all_intermediate_entries = batch_from_file(
                    env.TMP_DIR / filepath, sampling_rate=1.0
                )

                # Apply the same sampling indices as the final entries
                if sampled_indices is not None:
                    # Ensure we have enough entries
                    if len(all_intermediate_entries) != len(all_final_entries):
                        return ValidationState(
                            status=ValidationStatus.CRASHED,
                            reason=f"Intermediate file {filepath} has {len(all_intermediate_entries)} entries, "
                            f"but final file has {len(all_final_entries)} entries",
                            failing_indices=[i],
                            input_flops=input_flops,
                            output_flops=output_flops,
                        )
                    sampled_intermediate_entries = [
                        all_intermediate_entries[idx] for idx in sampled_indices
                    ]
                    intermediate_entries_list.append(sampled_intermediate_entries)
                else:
                    intermediate_entries_list.append(all_intermediate_entries)
            except Exception as e:
                return ValidationState(
                    status=ValidationStatus.CRASHED,
                    reason=str(e),
                    failing_indices=[i],
                    input_flops=input_flops,
                    output_flops=output_flops,
                )

        # Check data sampling on final file
        if not env.SKIP_DATA_SAMPLING_CHECK:
            sampling_n, dataset_name = _get_sampling_n_and_dataset_name(filepaths[-1])
            result, message = check_input_ids(
                file_path=env.TMP_DIR / filepaths[-1],
                tokenizer_name=engine.model_name_or_path,
                dataset_name=dataset_name,
                group_id=file_data.group_id,
                file_number=file_data.file_number,
                sampling_batch_size=len(all_final_entries) // sampling_n,
                sampling_n=sampling_n,
            )
            if not result:
                logger.info(f"Rejecting file {filepaths[-1]} because of {message}")
                return ValidationState(
                    status=ValidationStatus.REJECTED,
                    reason=message,
                    failing_indices=[len(filepaths) - 1],
                    input_flops=input_flops,
                    output_flops=output_flops,
                )

        # Validate all stages in a single forward pass
        validity, message, failing_stage_idx = await engine.validate_grouped_entries(
            final_entries, intermediate_entries_list
        )

        if validity == ValidationStatus.REJECTED:
            # Map the failing stage index to the file index
            # failing_stage_idx: 0 to len(intermediate_entries_list)-1 = intermediate stages
            #                   len(intermediate_entries_list) = final stage
            if failing_stage_idx is None or failing_stage_idx >= len(
                intermediate_entries_list
            ):
                # Final stage failed
                failing_file_index = len(filepaths) - 1
                logger.info(
                    f"Rejecting final file {filepaths[-1]} because of {message}"
                )
            else:
                # Intermediate stage failed
                failing_file_index = failing_stage_idx
                logger.info(
                    f"Rejecting due to intermediate file at index {failing_file_index}: "
                    f"{filepaths[failing_file_index]} - {message}"
                )

            return ValidationState(
                status=ValidationStatus.REJECTED,
                reason=message,
                failing_indices=[failing_file_index],
                input_flops=input_flops,
                output_flops=output_flops,
            )
        elif validity == ValidationStatus.CRASHED:
            logger.error(f"Error validating files: {message}")
            # For crashes, we don't know which specific file caused it
            return ValidationState(
                status=ValidationStatus.CRASHED,
                reason=message,
                input_flops=input_flops,
                output_flops=output_flops,
            )
        else:
            logger.info("Accepting all files")
            return ValidationState(
                status=ValidationStatus.ACCEPTED,
                input_flops=input_flops,
                output_flops=output_flops,
                sample_count=len(all_final_entries),
            )
    except Exception as e:
        logger.error(f"Error validating files: {e}")
        return ValidationState(
            status=ValidationStatus.CRASHED,
            reason=str(e),
        )
    finally:
        for filepath in filepaths:
            try:
                os.remove(env.TMP_DIR / filepath)
            except Exception:
                pass
