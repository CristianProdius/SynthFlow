import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pytest
import time
import asyncio
import json
from backend.services.tracking.performance_tracker import (
    PerformanceTracker, MetricType, PerformanceMetric,
    LatencyMeasurement, ThroughputMetrics
)


class TestPerformanceTracker:

    def setup_method(self):
        self.tracker = PerformanceTracker(window_size=10)

    def test_initialization(self):
        assert self.tracker.window_size == 10
        assert self.tracker._total_tokens == 0
        assert self.tracker._total_requests == 0
        assert len(self.tracker.metrics_history) == 0

    def test_measure_latency_context_manager(self):
        with self.tracker.measure_latency("test_operation") as measurement:
            time.sleep(0.01)  # Simulate work
            assert measurement.operation == "test_operation"

        assert measurement.success
        assert measurement.duration_ms > 10  # At least 10ms
        assert len(self.tracker.latency_measurements["test_operation"]) == 1

    def test_measure_latency_with_error(self):
        try:
            with self.tracker.measure_latency("error_operation"):
                raise ValueError("Test error")
        except ValueError:
            pass

        measurements = list(self.tracker.latency_measurements["error_operation"])
        assert len(measurements) == 1
        assert not measurements[0].success
        assert measurements[0].error == "Test error"
        assert self.tracker.error_counts["error_operation"] == 1

    @pytest.mark.asyncio
    async def test_measure_async_latency(self):
        async with self.tracker.measure_async_latency("async_operation") as measurement:
            await asyncio.sleep(0.01)
            assert measurement.operation == "async_operation"

        assert measurement.success
        assert measurement.duration_ms > 10

    def test_record_tokens_processed(self):
        self.tracker.record_tokens_processed(
            tokens=1000,
            duration_seconds=2.0,
            model="test-model",
            task_type="sentiment"
        )

        assert self.tracker._total_tokens == 1000
        assert self.tracker._total_requests == 1
        assert len(self.tracker.throughput_window) == 1
        assert len(self.tracker.metrics_history) == 1

        metric = self.tracker.metrics_history[0]
        assert metric.metric_type == MetricType.TOKEN_RATE
        assert metric.value == 500.0  # 1000 tokens / 2 seconds

    def test_get_latency_stats(self):
        # Add multiple latency measurements
        for i in range(5):
            with self.tracker.measure_latency("test_op"):
                time.sleep(0.001 * (i + 1))  # Variable sleep

        stats = self.tracker.get_latency_stats("test_op")

        assert stats["count"] == 5
        assert stats["mean_ms"] > 0
        assert stats["median_ms"] > 0
        assert stats["min_ms"] < stats["max_ms"]
        assert stats["success_rate"] == 1.0

    def test_get_latency_stats_empty(self):
        stats = self.tracker.get_latency_stats("nonexistent")

        assert stats["count"] == 0
        assert stats["mean_ms"] == 0
        assert stats["success_rate"] == 0

    def test_get_throughput_metrics(self):
        # Add multiple throughput measurements
        for i in range(3):
            self.tracker.record_tokens_processed(
                tokens=100 * (i + 1),
                duration_seconds=1.0
            )
            time.sleep(0.01)  # Small delay between records

        metrics = self.tracker.get_throughput_metrics()

        assert metrics.requests_completed == 3
        assert metrics.tokens_processed == 600  # 100 + 200 + 300
        assert metrics.average_tokens_per_request == 200

    def test_get_throughput_metrics_with_window(self):
        # Add old and recent data
        self.tracker.record_tokens_processed(500, 1.0)
        time.sleep(0.1)
        self.tracker.record_tokens_processed(300, 1.0)

        # Get metrics for last 0.05 seconds (should only include recent)
        metrics = self.tracker.get_throughput_metrics(window_seconds=0.05)

        # Might get 0 or 1 depending on exact timing
        assert metrics.requests_completed <= 1

    def test_model_performance_tracking(self):
        model = "test-model"

        # Add performance data
        with self.tracker.measure_latency("op1", model=model):
            time.sleep(0.01)

        self.tracker.record_tokens_processed(1000, 2.0, model=model)

        perf = self.tracker.get_model_performance(model)

        assert perf["model"] == model
        assert perf["total_requests"] == 1
        assert perf["total_tokens"] == 1000
        assert "latency_stats" in perf
        assert "throughput_stats" in perf

    def test_task_performance_tracking(self):
        task = "sentiment"

        # Add performance data
        with self.tracker.measure_latency("op1", task_type=task):
            time.sleep(0.01)

        self.tracker.record_tokens_processed(500, 1.0, task_type=task)

        perf = self.tracker.get_task_performance(task)

        assert perf["task_type"] == task
        assert perf["total_requests"] == 1
        assert perf["total_tokens"] == 500

    def test_error_rates(self):
        # Success operations
        for _ in range(3):
            with self.tracker.measure_latency("op1"):
                pass

        # Error operations
        for _ in range(2):
            try:
                with self.tracker.measure_latency("op1"):
                    raise Exception("Error")
            except:
                pass

        error_rates = self.tracker.get_error_rates()

        assert "op1" in error_rates
        assert error_rates["op1"] == 0.4  # 2 errors / 5 total

    def test_overall_stats(self):
        # Add various metrics
        with self.tracker.measure_latency("op1"):
            time.sleep(0.01)

        self.tracker.record_tokens_processed(1000, 2.0, model="model1")

        stats = self.tracker.get_overall_stats()

        assert stats["total_requests"] == 1
        assert stats["total_tokens"] == 1000
        assert "latency_stats" in stats
        assert "throughput_metrics" in stats
        assert "error_rates" in stats
        assert len(stats["models_tracked"]) == 1

    def test_percentile_calculation(self):
        # Add known latency values
        test_data = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

        p50 = self.tracker._percentile(test_data, 50)
        p95 = self.tracker._percentile(test_data, 95)

        assert 50 <= p50 <= 60  # Median should be around 55
        assert 95 <= p95 <= 100  # 95th percentile should be close to 95

    def test_start_end_operation(self):
        op_id = "test-op-123"

        start_time = self.tracker.start_operation(op_id)
        assert op_id in self.tracker.active_operations

        time.sleep(0.01)

        duration = self.tracker.end_operation(
            op_id,
            tokens=500,
            model="test-model",
            success=True
        )

        assert duration > 0.01
        assert op_id not in self.tracker.active_operations
        assert self.tracker._total_tokens == 500

    def test_export_metrics(self):
        # Add test data
        with self.tracker.measure_latency("op1", model="model1"):
            time.sleep(0.01)

        self.tracker.record_tokens_processed(1000, 2.0)

        json_export = self.tracker.export_metrics()
        data = json.loads(json_export)

        assert "overall_stats" in data
        assert "latency_by_operation" in data
        assert "model_performance" in data
        assert "task_performance" in data
        assert "recent_metrics" in data

    def test_reset(self):
        # Add data
        with self.tracker.measure_latency("op1"):
            pass

        self.tracker.record_tokens_processed(1000, 1.0)

        assert len(self.tracker.metrics_history) > 0
        assert self.tracker._total_tokens > 0

        self.tracker.reset()

        assert len(self.tracker.metrics_history) == 0
        assert self.tracker._total_tokens == 0
        assert self.tracker._total_requests == 0

    def test_window_size_limit(self):
        tracker = PerformanceTracker(window_size=5)

        # Add more than window size
        for i in range(10):
            tracker.record_tokens_processed(100, 1.0)

        # Should only keep last 5
        assert len(tracker.throughput_window) == 5

    def test_multiple_models_and_tasks(self):
        models = ["model1", "model2"]
        tasks = ["sentiment", "qa"]

        for model in models:
            for task in tasks:
                with self.tracker.measure_latency("op", model=model, task_type=task):
                    time.sleep(0.001)

                self.tracker.record_tokens_processed(
                    100, 1.0, model=model, task_type=task
                )

        assert len(self.tracker.model_performance) == 2
        assert len(self.tracker.task_performance) == 2

        for model in models:
            perf = self.tracker.get_model_performance(model)
            assert perf["total_requests"] == 2  # One for each task

        for task in tasks:
            perf = self.tracker.get_task_performance(task)
            assert perf["total_requests"] == 2  # One for each model


if __name__ == "__main__":
    pytest.main([__file__, "-v"])