"""Configuration loading and defaults."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping

from localbench.errors import ConfigError

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

@dataclass(frozen=True)
class Config:
    ollama_url: str = DEFAULT_OLLAMA_URL
    db_path: str = "localbench.db"
    request_timeout_s: float = 600.0
    sandbox_timeout_s: float = 20.0
    num_ctx: int = 8192
    temperature: float = 0.2
    think: bool = False

def load_config(path: str | None = None, env: Mapping[str, str] | None = None) -> Config:
    values: dict[str, object] = {}
    
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"Config file not found: {path}")
        try:
            data = tomllib.loads(p.read_bytes().decode("utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"Invalid TOML: {e}")
        
        table = data.get("localbench", {})
        config_fields = {f.name for f in fields(Config)}
        
        for key, val in table.items():
            if key not in config_fields:
                raise ConfigError(f"Unknown config key: {key}")
            
            if key in ("ollama_url", "db_path"):
                if not isinstance(val, str):
                    raise ConfigError(f"{key} must be a string")
                values[key] = val
            elif key == "num_ctx":
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ConfigError(f"{key} must be an integer")
                values[key] = val
            elif key in ("request_timeout_s", "sandbox_timeout_s", "temperature"):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ConfigError(f"{key} must be a number")
                values[key] = float(val)
            elif key == "think":
                if not isinstance(val, bool):
                    raise ConfigError(f"{key} must be a boolean")
                values[key] = val
            else:
                values[key] = val

    env = os.environ if env is None else env
    
    ollama_host = env.get("OLLAMA_HOST")
    if ollama_host:
        if not ollama_host.startswith(("http://", "https://")):
            ollama_host = "http://" + ollama_host
        values["ollama_url"] = ollama_host.rstrip("/")
        
    localbench_db = env.get("LOCALBENCH_DB")
    if localbench_db:
        values["db_path"] = localbench_db

    # Defaults for missing values
    values.setdefault("ollama_url", DEFAULT_OLLAMA_URL)
    values.setdefault("db_path", "localbench.db")
    values.setdefault("request_timeout_s", 600.0)
    values.setdefault("sandbox_timeout_s", 20.0)
    values.setdefault("num_ctx", 8192)
    values.setdefault("temperature", 0.2)
    values.setdefault("think", False)
    
    # Always strip trailing slash
    values["ollama_url"] = values["ollama_url"].rstrip("/")
    
    # Validation
    if values["request_timeout_s"] <= 0:
        raise ConfigError("request_timeout_s must be > 0")
    if values["sandbox_timeout_s"] <= 0:
        raise ConfigError("sandbox_timeout_s must be > 0")
    if values["num_ctx"] < 512:
        raise ConfigError("num_ctx must be >= 512")
    if not (0 <= values["temperature"] <= 2):
        raise ConfigError("temperature must be between 0 and 2")
        
    return Config(**values)
