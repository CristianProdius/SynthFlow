import time
import asyncio
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from collections import defaultdict, deque
from contextlib import contextmanager, asynccontextmanager
import json
import statistics
from enum import Enum


class MetricType(Enum):
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    TOKEN_RATE = "token_rate"
    ERROR_RATE = "error_rate"
    MEMORY = "memory"
    QUEUE_SIZE = "queue_size"


@dataclass
class PerformanceMetric:
    metric_type: MetricType
    value: float
    unit: str
    timestamp: datetime
    model: Optional[str] = None
    task_type: Optional[str] = None
    session_id: Optional[str] = None
    dataset_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LatencyMeasurement:
    operation: str
    start_time: float
    end_time: float
    duration_ms: float
    success: bool
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ThroughputMetrics:
    tokens_processed: int
    time_elapsed_seconds: float
    tokens_per_second: float
    requests_completed: int
    requests_per_second: float
    average_tokens_per_request: float


class PerformanceTracker:

    def __init__(self, window_size: int = 100, enable_memory_tracking: bool = False):
        self.window_size = window_size
        self.enable_memory_tracking = enable_memory_tracking

        self.metrics_history: List[PerformanceMetric] = []
        self.latency_measurements: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self.throughput_window: deque = deque(maxlen=window_size)
        self.error_counts: Dict[str, int] = defaultdict(int)
        self.success_counts: Dict[str, int] = defaultdict(int)

        self.active_operations: Dict[str, float] = {}

        self.model_performance: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.task_performance: Dict[str, Dict[str, List[float]]] = defaultdict(
            lambda: defaultdict(list)
        )

        self._start_time = time.time()
        self._total_tokens = 0
        self._total_requests = 0

    @contextmanager
    def measure_latency(
        self,
        operation: str,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        start_time = time.perf_counter()
        measurement = LatencyMeasurement(
            operation=operation,
            start_time=start_time,
            end_time=0,
            duration_ms=0,
            success=False,
            metadata=metadata or {}
        )

        try:
            yield measurement
            measurement.success = True
        except Exception as e:
            measurement.success = False
            measurement.error = str(e)
            self.error_counts[operation] += 1
            raise
        finally:
            end_time = time.perf_counter()
            measurement.end_time = end_time
            measurement.duration_ms = (end_time - start_time) * 1000

            self._record_latency(measurement, model, task_type)

            if measurement.success:
                self.success_counts[operation] += 1

    @asynccontextmanager
    async def measure_async_latency(
        self,
        operation: str,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        start_time = time.perf_counter()
        measurement = LatencyMeasurement(
            operation=operation,
            start_time=start_time,
            end_time=0,
            duration_ms=0,
            success=False,
            metadata=metadata or {}
        )

        try:
            yield measurement
            measurement.success = True
        except Exception as e:
            measurement.success = False
            measurement.error = str(e)
            self.error_counts[operation] += 1
            raise
        finally:
            end_time = time.perf_counter()
            measurement.end_time = end_time
            measurement.duration_ms = (end_time - start_time) * 1000

            self._record_latency(measurement, model, task_type)

            if measurement.success:
                self.success_counts[operation] += 1

    def _record_latency(
        self,
        measurement: LatencyMeasurement,
        model: Optional[str] = None,
        task_type: Optional[str] = None
    ):
        self.latency_measurements[measurement.operation].append(measurement)

        metric = PerformanceMetric(
            metric_type=MetricType.LATENCY,
            value=measurement.duration_ms,
            unit="ms",
            timestamp=datetime.now(),
            model=model,
            task_type=task_type,
            metadata={"operation": measurement.operation, "success": measurement.success}
        )
        self.metrics_history.append(metric)

        if model:
            self.model_performance[model]["latency"].append(measurement.duration_ms)

        if task_type:
            self.task_performance[task_type]["latency"].append(measurement.duration_ms)

    def record_tokens_processed(
        self,
        tokens: int,
        duration_seconds: float,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
        session_id: Optional[str] = None,
        dataset_id: Optional[str] = None
    ):
        tokens_per_second = tokens / duration_seconds if duration_seconds > 0 else 0

        self._total_tokens += tokens
        self._total_requests += 1

        self.throughput_window.append({
            "tokens": tokens,
            "duration": duration_seconds,
            "timestamp": time.time(),
            "model": model,
            "task_type": task_type
        })

        metric = PerformanceMetric(
            metric_type=MetricType.TOKEN_RATE,
            value=tokens_per_second,
            unit="tokens/sec",
            timestamp=datetime.now(),
            model=model,
            task_type=task_type,
            session_id=session_id,
            dataset_id=dataset_id,
            metadata={"total_tokens": tokens, "duration_seconds": duration_seconds}
        )
        self.metrics_history.append(metric)

        if model:
            self.model_performance[model]["tokens_per_second"].append(tokens_per_second)
            self.model_performance[model]["total_tokens"].append(tokens)

        if task_type:
            self.task_performance[task_type]["tokens_per_second"].append(tokens_per_second)
            self.task_performance[task_type]["total_tokens"].append(tokens)

    def get_latency_stats(self, operation: Optional[str] = None) -> Dict[str, Any]:
        if operation:
            measurements = list(self.latency_measurements.get(operation, []))
        else:
            measurements = []
            for op_measurements in self.latency_measurements.values():
                measurements.extend(op_measurements)

        if not measurements:
            return {
                "count": 0,
                "mean_ms": 0,
                "median_ms": 0,
                "min_ms": 0,
                "max_ms": 0,
                "p95_ms": 0,
                "p99_ms": 0,
                "std_dev_ms": 0,
                "success_rate": 0
            }

        latencies = [m.duration_ms for m in measurements]
        successful = sum(1 for m in measurements if m.success)

        return {
            "count": len(measurements),
            "mean_ms": statistics.mean(latencies),
            "median_ms": statistics.median(latencies),
            "min_ms": min(latencies),
            "max_ms": max(latencies),
            "p95_ms": self._percentile(latencies, 95),
            "p99_ms": self._percentile(latencies, 99),
            "std_dev_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
            "success_rate": successful / len(measurements) if measurements else 0
        }

    def get_throughput_metrics(self, window_seconds: Optional[float] = None) -> ThroughputMetrics:
        if not self.throughput_window:
            return ThroughputMetrics(
                tokens_processed=0,
                time_elapsed_seconds=0,
                tokens_per_second=0,
                requests_completed=0,
                requests_per_second=0,
                average_tokens_per_request=0
            )

        current_time = time.time()

        if window_seconds:
            cutoff_time = current_time - window_seconds
            recent_data = [d for d in self.throughput_window if d["timestamp"] >= cutoff_time]
        else:
            recent_data = list(self.throughput_window)

        if not recent_data:
            return ThroughputMetrics(
                tokens_processed=0,
                time_elapsed_seconds=0,
                tokens_per_second=0,
                requests_completed=0,
                requests_per_second=0,
                average_tokens_per_request=0
            )

        total_tokens = sum(d["tokens"] for d in recent_data)
        total_duration = sum(d["duration"] for d in recent_data)
        request_count = len(recent_data)

        time_window = max(d["timestamp"] for d in recent_data) - min(d["timestamp"] for d in recent_data)
        if time_window == 0:
            time_window = total_duration

        return ThroughputMetrics(
            tokens_processed=total_tokens,
            time_elapsed_seconds=time_window,
            tokens_per_second=total_tokens / total_duration if total_duration > 0 else 0,
            requests_completed=request_count,
            requests_per_second=request_count / time_window if time_window > 0 else 0,
            average_tokens_per_request=total_tokens / request_count if request_count > 0 else 0
        )

    def get_model_performance(self, model: str) -> Dict[str, Any]:
        if model not in self.model_performance:
            return {
                "model": model,
                "latency_stats": {},
                "throughput_stats": {},
                "total_requests": 0,
                "total_tokens": 0
            }

        perf_data = self.model_performance[model]

        latency_stats = {}
        if "latency" in perf_data and perf_data["latency"]:
            latencies = perf_data["latency"]
            latency_stats = {
                "mean_ms": statistics.mean(latencies),
                "median_ms": statistics.median(latencies),
                "min_ms": min(latencies),
                "max_ms": max(latencies),
                "p95_ms": self._percentile(latencies, 95),
                "p99_ms": self._percentile(latencies, 99)
            }

        throughput_stats = {}
        if "tokens_per_second" in perf_data and perf_data["tokens_per_second"]:
            tps = perf_data["tokens_per_second"]
            throughput_stats = {
                "mean_tokens_per_second": statistics.mean(tps),
                "median_tokens_per_second": statistics.median(tps),
                "max_tokens_per_second": max(tps)
            }

        return {
            "model": model,
            "latency_stats": latency_stats,
            "throughput_stats": throughput_stats,
            "total_requests": len(perf_data.get("latency", [])),
            "total_tokens": sum(perf_data.get("total_tokens", []))
        }

    def get_task_performance(self, task_type: str) -> Dict[str, Any]:
        if task_type not in self.task_performance:
            return {
                "task_type": task_type,
                "latency_stats": {},
                "throughput_stats": {},
                "total_requests": 0,
                "total_tokens": 0
            }

        perf_data = self.task_performance[task_type]

        latency_stats = {}
        if "latency" in perf_data and perf_data["latency"]:
            latencies = perf_data["latency"]
            latency_stats = {
                "mean_ms": statistics.mean(latencies),
                "median_ms": statistics.median(latencies),
                "min_ms": min(latencies),
                "max_ms": max(latencies),
                "p95_ms": self._percentile(latencies, 95),
                "p99_ms": self._percentile(latencies, 99)
            }

        throughput_stats = {}
        if "tokens_per_second" in perf_data and perf_data["tokens_per_second"]:
            tps = perf_data["tokens_per_second"]
            throughput_stats = {
                "mean_tokens_per_second": statistics.mean(tps),
                "median_tokens_per_second": statistics.median(tps),
                "max_tokens_per_second": max(tps)
            }

        return {
            "task_type": task_type,
            "latency_stats": latency_stats,
            "throughput_stats": throughput_stats,
            "total_requests": len(perf_data.get("latency", [])),
            "total_tokens": sum(perf_data.get("total_tokens", []))
        }

    def get_error_rates(self) -> Dict[str, float]:
        error_rates = {}

        for operation in set(list(self.error_counts.keys()) + list(self.success_counts.keys())):
            total = self.error_counts[operation] + self.success_counts[operation]
            if total > 0:
                error_rates[operation] = self.error_counts[operation] / total
            else:
                error_rates[operation] = 0.0

        return error_rates

    def get_overall_stats(self) -> Dict[str, Any]:
        runtime_seconds = time.time() - self._start_time

        all_latencies = []
        for measurements in self.latency_measurements.values():
            all_latencies.extend([m.duration_ms for m in measurements])

        latency_stats = {}
        if all_latencies:
            latency_stats = {
                "mean_ms": statistics.mean(all_latencies),
                "median_ms": statistics.median(all_latencies),
                "min_ms": min(all_latencies),
                "max_ms": max(all_latencies),
                "p95_ms": self._percentile(all_latencies, 95),
                "p99_ms": self._percentile(all_latencies, 99)
            }

        throughput = self.get_throughput_metrics()

        return {
            "runtime_seconds": runtime_seconds,
            "total_requests": self._total_requests,
            "total_tokens": self._total_tokens,
            "overall_tokens_per_second": self._total_tokens / runtime_seconds if runtime_seconds > 0 else 0,
            "overall_requests_per_second": self._total_requests / runtime_seconds if runtime_seconds > 0 else 0,
            "latency_stats": latency_stats,
            "throughput_metrics": {
                "tokens_per_second": throughput.tokens_per_second,
                "requests_per_second": throughput.requests_per_second,
                "average_tokens_per_request": throughput.average_tokens_per_request
            },
            "error_rates": self.get_error_rates(),
            "models_tracked": list(self.model_performance.keys()),
            "tasks_tracked": list(self.task_performance.keys())
        }

    def _percentile(self, data: List[float], percentile: float) -> float:
        if not data:
            return 0

        sorted_data = sorted(data)
        index = (len(sorted_data) - 1) * percentile / 100
        lower = int(index)
        upper = lower + 1

        if upper >= len(sorted_data):
            return sorted_data[lower]

        weight = index - lower
        return sorted_data[lower] * (1 - weight) + sorted_data[upper] * weight

    def export_metrics(self, filepath: Optional[str] = None) -> str:
        export_data = {
            "exported_at": datetime.now().isoformat(),
            "overall_stats": self.get_overall_stats(),
            "latency_by_operation": {
                op: self.get_latency_stats(op)
                for op in self.latency_measurements.keys()
            },
            "model_performance": {
                model: self.get_model_performance(model)
                for model in self.model_performance.keys()
            },
            "task_performance": {
                task: self.get_task_performance(task)
                for task in self.task_performance.keys()
            },
            "recent_metrics": [
                {
                    "type": m.metric_type.value,
                    "value": m.value,
                    "unit": m.unit,
                    "timestamp": m.timestamp.isoformat(),
                    "model": m.model,
                    "task_type": m.task_type
                }
                for m in self.metrics_history[-100:]
            ]
        }

        json_data = json.dumps(export_data, indent=2)

        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_data)

        return json_data

    def reset(self):
        self.metrics_history.clear()
        self.latency_measurements.clear()
        self.throughput_window.clear()
        self.error_counts.clear()
        self.success_counts.clear()
        self.active_operations.clear()
        self.model_performance.clear()
        self.task_performance.clear()
        self._start_time = time.time()
        self._total_tokens = 0
        self._total_requests = 0

    def start_operation(self, operation_id: str) -> float:
        start_time = time.perf_counter()
        self.active_operations[operation_id] = start_time
        return start_time

    def end_operation(
        self,
        operation_id: str,
        tokens: Optional[int] = None,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
        success: bool = True
    ) -> float:
        if operation_id not in self.active_operations:
            return 0

        start_time = self.active_operations.pop(operation_id)
        duration = time.perf_counter() - start_time

        measurement = LatencyMeasurement(
            operation=operation_id,
            start_time=start_time,
            end_time=time.perf_counter(),
            duration_ms=duration * 1000,
            success=success
        )

        self._record_latency(measurement, model, task_type)

        if tokens:
            self.record_tokens_processed(tokens, duration, model, task_type)

        return duration