from pathlib import Path
import pyarrow.parquet as pq
import logging
import pyarrow as pa

logger = logging.getLogger(__name__)

pa_schema = pa.schema(
    [
        ("input_tokens", pa.list_(pa.int32())),
        ("output_tokens", pa.list_(pa.int32())),
        ("input_logprobs", pa.list_(pa.float32())),  # Optional - can be null
        ("output_logprobs", pa.list_(pa.float32())),  # Optional - can be null
        ("prompt", pa.string()),
        ("problem_id", pa.string()),
        ("completion", pa.string()),
        ("advantages", pa.float32()),
        ("rewards", pa.float32()),
        ("task_rewards", pa.float32()),
        ("length_penalties", pa.float32()),
        ("proofs", pa.binary()),
        ("step", pa.int32()),
        ("target_lengths", pa.int32()),
        ("task_type", pa.string()),
        ("seed", pa.int64()),  # Optional - can be null
        ("temperature", pa.float32()),
    ]
)


def validate_schema_pa_file(file: Path):
    """Check if the schema of the parquet file is the same as the schema of the pa_schema"""
    try:
        parquet_schema = pq.read_schema(file)
        result = parquet_schema.equals(pa_schema)
        if not result:
            logger.error(f"Parquet schema: {parquet_schema}")
            logger.error(f"PA schema: {pa_schema}")
        return result
    except Exception as e:
        logger.error(f"Error reading schema for file {file}: {e}")
        return False
