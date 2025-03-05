from typing import TYPE_CHECKING, Any, List
import os

if TYPE_CHECKING:
    SKIP_FILESHA_CHECK: bool = False

_env = {
    "SKIP_FILESHA_CHECK": lambda: os.getenv("SKIP_FILESHA_CHECK", "false").lower()
    in ["true", "1", "yes", "y"],
}


def __getattr__(name: str) -> Any:
    if name not in _env:
        raise AttributeError(f"Invalid environment variable: {name}")
    return _env[name]()


def __dir__() -> List[str]:
    return list(_env.keys())
