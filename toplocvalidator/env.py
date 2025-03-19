from typing import TYPE_CHECKING, Any, List
from pathlib import Path
import os

if TYPE_CHECKING:
    SKIP_FILESHA_CHECK: bool = False
    TMP_DIR: Path = Path("/tmp/toplocvalidator")
    DISABLE_CACHING: bool = False
    USE_STEP_RELOAD: bool = False
    TOPLOCVALIDATOR_AUTH_TOKEN: str = ""
    GCP_CREDENTIALS: str = ""

_env = {
    "SKIP_FILESHA_CHECK": lambda: os.getenv("SKIP_FILESHA_CHECK", "false").lower()
    in ["true", "1", "yes", "y"],
    "TMP_DIR": lambda: Path(os.getenv("TMP_DIR", "/tmp/toplocvalidator")),
    "DISABLE_CACHING": lambda: os.getenv("DISABLE_CACHING", "false").lower()
    in ["true", "1", "yes", "y"],
    "USE_STEP_RELOAD": lambda: os.getenv("USE_STEP_RELOAD", "false").lower()
    in ["true", "1", "yes", "y"],
    "TOPLOCVALIDATOR_AUTH_TOKEN": lambda: os.getenv("TOPLOCVALIDATOR_AUTH_TOKEN", ""),
    "GCP_CREDENTIALS": lambda: os.getenv("GCP_CREDENTIALS", ""),
}


def __getattr__(name: str) -> Any:
    if name not in _env:
        raise AttributeError(f"Invalid environment variable: {name}")
    return _env[name]()


def __dir__() -> List[str]:
    return list(_env.keys())
