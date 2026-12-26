"""localbench exceptions."""
from __future__ import annotations

class LocalBenchError(Exception): ...

class ConfigError(LocalBenchError): ...

class TaskError(LocalBenchError): ...

class StorageError(LocalBenchError): ...

class OllamaError(LocalBenchError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
