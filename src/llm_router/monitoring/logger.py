from __future__ import annotations

import logging
import sys
from typing import Any

import structlog


class Logger:
    """Structured JSON logger for the LLM Router."""

    def __init__(self, level: str = "INFO", log_format: str = "json") -> None:
        self._level = getattr(logging, level.upper(), logging.INFO)
        self._log_format = log_format
        self._logger = self._build_logger()
        self._request_id: str | None = None

    def _build_logger(self) -> structlog.stdlib.BoundLogger:
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.stdlib.filter_by_level,
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                (
                    structlog.processors.JSONRenderer()
                    if self._log_format == "json"
                    else structlog.dev.ConsoleRenderer()
                ),
            ],
            wrapper_class=structlog.stdlib.BoundLogger,
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )
        logging.basicConfig(
            format="%(message)s",
            stream=sys.stdout,
            level=self._level,
        )
        return structlog.get_logger()

    def bind(self, **kwargs: Any) -> None:
        structlog.contextvars.bind_contextvars(**kwargs)

    def unbind(self, *keys: str) -> None:
        structlog.contextvars.unbind_contextvars(*keys)

    def set_request_id(self, request_id: str) -> None:
        self._request_id = request_id
        self.bind(request_id=request_id)

    def info(self, event: str, **kwargs: Any) -> None:
        self._logger.info(event, **kwargs)

    def warning(self, event: str, **kwargs: Any) -> None:
        self._logger.warning(event, **kwargs)

    def error(self, event: str, **kwargs: Any) -> None:
        self._logger.error(event, **kwargs)

    def debug(self, event: str, **kwargs: Any) -> None:
        self._logger.debug(event, **kwargs)
