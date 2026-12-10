"""Read the project-level ``.env`` file into ``os.environ``, plus env and logging helpers.

No third-party dependency: the file is a plain ``KEY=VALUE`` list. Existing
environment variables win, so a shell override still takes precedence.
"""
from __future__ import annotations

import logging
import os
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
LOG_FILE = ROOT / "knowledge_base_output" / "app.log"

_LOG_LOCK = threading.Lock()
_LOG_READY = False


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if not key:
            continue
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def env_str(key: str, default: str = "") -> str:
    value = os.getenv(key)
    return value.strip() if value is not None else default


def env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def get_logger(name: str = "app") -> logging.Logger:
    """返回项目统一 logger，首次调用时配置控制台与滚动文件（5MB x 3）处理器。"""
    global _LOG_READY
    root_logger = logging.getLogger("knowledge_assistant")
    with _LOG_LOCK:
        if not _LOG_READY:
            root_logger.setLevel(logging.INFO)
            root_logger.propagate = False
            formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            if not root_logger.handlers:
                stream = logging.StreamHandler()
                stream.setFormatter(formatter)
                root_logger.addHandler(stream)
                try:
                    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
                    file_handler = RotatingFileHandler(
                        LOG_FILE,
                        maxBytes=5 * 1024 * 1024,
                        backupCount=3,
                        encoding="utf-8",
                    )
                    file_handler.setFormatter(formatter)
                    root_logger.addHandler(file_handler)
                except OSError:
                    pass
            _LOG_READY = True
    clean_name = name.removeprefix("knowledge_assistant.")
    return logging.getLogger(f"knowledge_assistant.{clean_name}")
