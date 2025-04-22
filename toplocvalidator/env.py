from typing import TYPE_CHECKING, Any, List
from pathlib import Path
import os

if TYPE_CHECKING:
    SKIP_FILESHA_CHECK: bool = False
    TMP_DIR: Path = Path("/tmp/toplocvalidator")
    DISABLE_CACHING: bool = False
    USE_STEP_RELOAD: bool = False
    ASYNC_LEVEL: int = 1
    TOPLOCVALIDATOR_AUTH_TOKEN: str = ""
    GCP_CREDENTIALS: str = ""
    SHARDCAST_SERVERS: list[str] | None = None
    SHARDCAST_OUTPUT_DIR: Path = Path("/tmp/shardcast")
    SHARDCAST_VERSIONS_TO_KEEP: int = -1
    SHARDCAST_BACKLOG_VERSION: int = -1
    DEBUG_ALWAYS_ACCEPT: bool = False
    ENABLE_VLLM_TQDM: bool = False
    TOPLOC_SAMPLING_RATE: float = 1.0
    TOPLOC_MIN_ALLOWED_FAILURES: int = 0
    TOPLOC_RATIO_ALLOWED_FAILURES: float = 0.00
    TOPLOC_LOG_LEVEL: str = "INFO"
    REJECT_BAD_VERSIONS: bool = True
    TOPLOC_LEAKY_CONST: int = 3
    SKIP_VALIDATION: bool = False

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
    "SKIP_VALIDATION": lambda: os.getenv("SKIP_VALIDATION", "false").lower()
    in ["true", "1", "yes", "y"],
}


def __getattr__(name: str) -> Any:
    if name not in _env:
        raise AttributeError(f"Invalid environment variable: {name}")
    return _env[name]()


def __dir__() -> List[str]:
    return list(_env.keys())
