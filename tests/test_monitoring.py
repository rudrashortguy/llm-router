from __future__ import annotations

from llm_router.monitoring.logger import Logger
from llm_router.monitoring.metrics import MetricsCollector


class TestLogger:
    def test_logger_initialization(self):
        logger = Logger(level="INFO", log_format="text")
        assert logger is not None
        logger.info("test_event", key="value")

    def test_logger_json_format(self):
        logger = Logger(level="DEBUG", log_format="json")
        logger.debug("debug_event")
        logger.warning("warn_event")
        logger.error("error_event")

    def test_logger_bind_unbind(self):
        logger = Logger(level="INFO", log_format="text")
        logger.bind(request_id="abc123")
        logger.unbind("request_id")

    def test_logger_set_request_id(self):
        logger = Logger(level="INFO", log_format="text")
        logger.set_request_id("req-001")


class TestMetricsCollector:
    def test_metrics_disabled(self):
        metrics = MetricsCollector(port=0, enabled=False)
        metrics.observe_request("test", "model", "success", 100, 0.001, 10, 20)
        metrics.record_error("test", "timeout")
        metrics.set_provider_available("test", True)
        metrics.record_cache_hit()
        metrics.record_cache_miss()
        metrics.track_request("req1")
        metrics.release_request("req1")

    def test_metrics_enabled_no_start(self):
        metrics = MetricsCollector(port=9999, enabled=True)
        assert metrics.enabled is True
        metrics.record_cache_hit()
        metrics.record_cache_miss()
