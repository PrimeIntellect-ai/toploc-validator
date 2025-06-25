from typing import TYPE_CHECKING, Any, List
from pathlib import Path
import os

if TYPE_CHECKING:
    TMP_DIR: Path = Path("/tmp/toplocvalidator")
    DISABLE_CACHING: bool = False  # Feature flag
    USE_STEP_RELOAD: bool = False  # Feature flag
    TOPLOCVALIDATOR_AUTH_TOKEN: str = ""
    GCP_CREDENTIALS: str = ""
    GCP_PULL_TIMEOUT: int = 5  # Timeout in seconds for GCP file pull operations
    SKIP_DATA_SAMPLING_CHECK: bool = False  # Feature flag
    SKIP_TOPLOC2_CHECK: bool = True  # Feature flag
    SKIP_PARQUET_SCHEMA_CHECK: bool = False  # Feature flag
    # Filesha check
    SKIP_FILESHA_CHECK: bool = False  # Feature flag
    # Async check
    REJECT_BAD_VERSIONS: bool = True
    ASYNC_LEVEL: int = 1
    # Shardcast related
    SHARDCAST_SERVERS: list[str] | None = None
    SHARDCAST_OUTPUT_DIR: Path = Path("/tmp/shardcast")
    SHARDCAST_VERSIONS_TO_KEEP: int = -1
    SHARDCAST_BACKLOG_VERSION: int = -1

    DEBUG_ALWAYS_ACCEPT: bool = False  # Feature flag
    ENABLE_VLLM_TQDM: bool = False
    # Toploc 1 check
    TOPLOC_SAMPLING_RATE: float = 1.0
    TOPLOC_MIN_ALLOWED_FAILURES: int = 0
    TOPLOC_RATIO_ALLOWED_FAILURES: float = 0.00

    TOPLOC_LOG_LEVEL: str = "INFO"
    TOPLOC_LEAKY_CONST: int = 3

    # Toploc 2 check
    TOPLOC2_LEAD_THRESHOLD: float = 2.0
    TOPLOC2_LEAD_UPPER_THRESHOLD: float = 15.0
    TOPLOC2_PER_BATCH_FORGIVENESS: int = 10
    TOPLOC2_JUST_PRINT_LEAD_COUNT: bool = False

    TOPLOC_DISCORD_WEBHOOK: str = ""
    TOPLOC_FLOP_SCALE_FACTOR: int = 1

    # Worker configuration for distributed validation
    WORKER_URLS: list[str] | None = None  # Comma-separated list of worker URLs
    ENABLE_DISTRIBUTED: bool = False  # Enable distributed validation

_env = {
    "SKIP_FILESHA_CHECK": lambda: os.getenv("SKIP_FILESHA_CHECK", "false").lower()
    in ["true", "1", "yes", "y"],
    "TMP_DIR": lambda: Path(os.getenv("TMP_DIR", "/tmp/toplocvalidator")),
    "DISABLE_CACHING": lambda: os.getenv("DISABLE_CACHING", "false").lower()
    in ["true", "1", "yes", "y"],
    "USE_STEP_RELOAD": lambda: os.getenv("USE_STEP_RELOAD", "false").lower()
    in ["true", "1", "yes", "y"],
    "ASYNC_LEVEL": lambda: int(os.getenv("ASYNC_LEVEL", "1")),
    "TOPLOCVALIDATOR_AUTH_TOKEN": lambda: os.getenv("TOPLOCVALIDATOR_AUTH_TOKEN", ""),
    "GCP_CREDENTIALS": lambda: os.getenv("GCP_CREDENTIALS", ""),
    "GCP_PULL_TIMEOUT": lambda: int(os.getenv("GCP_PULL_TIMEOUT", "5")),
    "SHARDCAST_SERVERS": lambda: os.getenv("SHARDCAST_SERVERS", "").split(",")
    if os.getenv("SHARDCAST_SERVERS", "")
    else None,
    "SHARDCAST_OUTPUT_DIR": lambda: Path(
        os.getenv("SHARDCAST_OUTPUT_DIR", "/tmp/shardcast")
    ),
    "SHARDCAST_VERSIONS_TO_KEEP": lambda: int(
        os.getenv("SHARDCAST_VERSIONS_TO_KEEP", "-1")
    ),
    "SHARDCAST_BACKLOG_VERSION": lambda: int(
        os.getenv("SHARDCAST_BACKLOG_VERSION", "-1")
    ),
    "DEBUG_ALWAYS_ACCEPT": lambda: os.getenv("DEBUG_ALWAYS_ACCEPT", "false").lower()
    in ["true", "1", "yes", "y"],
    "ENABLE_VLLM_TQDM": lambda: os.getenv("ENABLE_VLLM_TQDM", "false").lower()
    in ["true", "1", "yes", "y"],
    "TOPLOC_SAMPLING_RATE": lambda: float(os.getenv("TOPLOC_SAMPLING_RATE", "1.0")),
    "TOPLOC_MIN_ALLOWED_FAILURES": lambda: int(
        os.getenv("TOPLOC_MIN_ALLOWED_FAILURES", "0")
    ),
    "TOPLOC_RATIO_ALLOWED_FAILURES": lambda: float(
        os.getenv("TOPLOC_RATIO_ALLOWED_FAILURES", "0.0")
    ),
    "TOPLOC_LOG_LEVEL": lambda: os.getenv("TOPLOC_LOG_LEVEL", "INFO"),
    "REJECT_BAD_VERSIONS": lambda: os.getenv("REJECT_BAD_VERSIONS", "true").lower()
    in ["true", "1", "yes", "y"],
    "TOPLOC_LEAKY_CONST": lambda: int(os.getenv("TOPLOC_LEAKY_CONST", "3")),
    "SKIP_DATA_SAMPLING_CHECK": lambda: os.getenv(
        "SKIP_DATA_SAMPLING_CHECK", "false"
    ).lower()
    in ["true", "1", "yes", "y"],
    "SKIP_TOPLOC2_CHECK": lambda: os.getenv("SKIP_TOPLOC2_CHECK", "true").lower()
    in ["true", "1", "yes", "y"],
    "SKIP_PARQUET_SCHEMA_CHECK": lambda: os.getenv(
        "SKIP_PARQUET_SCHEMA_CHECK", "false"
    ).lower()
    in ["true", "1", "yes", "y"],
    "TOPLOC2_LEAD_THRESHOLD": lambda: float(os.getenv("TOPLOC2_LEAD_THRESHOLD", "2.0")),
    "TOPLOC2_LEAD_UPPER_THRESHOLD": lambda: float(
        os.getenv("TOPLOC2_LEAD_UPPER_THRESHOLD", "15")
    ),
    "TOPLOC2_PER_BATCH_FORGIVENESS": lambda: int(
        os.getenv("TOPLOC2_PER_BATCH_FORGIVENESS", "10")
    ),
    "TOPLOC2_JUST_PRINT_LEAD_COUNT": lambda: os.getenv(
        "TOPLOC2_JUST_PRINT_LEAD_COUNT", "false"
    ).lower()
    in ["true", "1", "yes", "y"],
    "TOPLOC_DISCORD_WEBHOOK": lambda: os.getenv("TOPLOC_DISCORD_WEBHOOK", ""),
    "TOPLOC_FLOP_SCALE_FACTOR": lambda: int(os.getenv("TOPLOC_FLOP_SCALE_FACTOR", "1")),
    "WORKER_URLS": lambda: os.getenv("WORKER_URLS", "").split(",")
    if os.getenv("WORKER_URLS", "")
    else None,
    "ENABLE_DISTRIBUTED": lambda: os.getenv("ENABLE_DISTRIBUTED", "false").lower()
    in ["true", "1", "yes", "y"],
}


def __getattr__(name: str) -> Any:
    if name not in _env:
        raise AttributeError(f"Invalid environment variable: {name}")
    return _env[name]()


def __dir__() -> List[str]:
    return list(_env.keys())
