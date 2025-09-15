"""
Integration tests for all tracking components working together.
Tests the interaction between CostTracker, PerformanceTracker, and OutputValidator.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pytest
import time
import json
from datetime import datetime

from backend.services.tracking.cost_tracker import CostTracker
from backend.services.tracking.performance_tracker import PerformanceTracker
from backend.services.tracking.validator import OutputValidator, TaskType, ValidationLevel


class TestTrackingIntegration:

    def setup_method(self):
        self.cost_tracker = CostTracker()
        self.performance_tracker = PerformanceTracker()
        self.validator = OutputValidator(ValidationLevel.MODERATE)

    def test_complete_generation_tracking(self):
        """Test tracking a complete generation process with all components."""

        session_id = "test-session-001"
        dataset_id = "test-dataset-001"
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        task_type = TaskType.SENTIMENT

        # Simulate generating 5 examples
        for i in range(5):
            example_id = f"example-{i}"

            # Start performance tracking
            with self.performance_tracker.measure_latency(
                f"generate_{example_id}",
                model=model,
                task_type=task_type.value
            ) as measurement:

                # Simulate generation time
                time.sleep(0.01)

                # Generate mock output
                output = {
                    "text": f"This is example text {i}",
                    "sentiment": "positive" if i % 2 == 0 else "negative",
                    "confidence": 0.85 + (i * 0.02),
                    "reasoning": f"The text analysis shows clear indicators of the sentiment based on linguistic patterns {i}"
                }

                # Validate output
                validation_result = self.validator.validate(output, task_type)

                # Track tokens and cost
                token_usage = {
                    "prompt_tokens": 50 + i * 10,
                    "completion_tokens": 100 + i * 20,
                    "total_tokens": 150 + i * 30
                }

                cost = self.cost_tracker.calculate_cost(
                    model=model,
                    token_usage=token_usage,
                    session_id=session_id,
                    dataset_id=dataset_id,
                    metadata={"example_id": example_id}
                )

                # Record performance metrics
                self.performance_tracker.record_tokens_processed(
                    tokens=token_usage["total_tokens"],
                    duration_seconds=measurement.duration_ms / 1000,
                    model=model,
                    task_type=task_type.value,
                    session_id=session_id,
                    dataset_id=dataset_id
                )

                # Assertions for each iteration
                assert validation_result.is_valid
                assert validation_result.score > 0.8
                assert cost > 0

        # Check aggregated results
        session_cost = self.cost_tracker.get_session_cost(session_id)
        assert session_cost["entry_count"] == 5
        assert session_cost["total_cost_usd"] > 0

        dataset_cost = self.cost_tracker.get_dataset_cost(dataset_id)
        assert dataset_cost["example_count"] == 5

        model_perf = self.performance_tracker.get_model_performance(model)
        assert model_perf["total_requests"] == 5

        task_perf = self.performance_tracker.get_task_performance(task_type.value)
        assert task_perf["total_requests"] == 5

    def test_error_handling_integration(self):
        """Test how components handle errors during generation."""

        session_id = "error-session"

        # Simulate successful generation
        with self.performance_tracker.measure_latency("success_op"):
            time.sleep(0.01)
            output = {
                "text": "Valid text",
                "sentiment": "positive",
                "confidence": 0.9,
                "reasoning": "Clear positive indicators in the text"
            }
            result = self.validator.validate(output, TaskType.SENTIMENT)
            assert result.is_valid

        # Simulate failed generation with invalid output
        try:
            with self.performance_tracker.measure_latency("error_op"):
                time.sleep(0.01)
                invalid_output = "{'invalid': json}"
                result = self.validator.validate(invalid_output, TaskType.SENTIMENT)
                assert not result.is_valid
                raise ValueError("Generation failed")
        except ValueError:
            pass

        # Check error tracking
        error_rates = self.performance_tracker.get_error_rates()
        assert "error_op" in error_rates
        assert error_rates["error_op"] == 1.0  # 100% error rate

    def test_batch_processing_tracking(self):
        """Test tracking batch processing of multiple datasets."""

        datasets = ["dataset-A", "dataset-B", "dataset-C"]
        models = [
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            "mistralai/Mixtral-8x7B-Instruct-v0.1"
        ]
        task_types = [TaskType.SENTIMENT, TaskType.QA_SIMPLE, TaskType.REASONING]

        total_examples = 0

        for dataset_idx, dataset_id in enumerate(datasets):
            model = models[dataset_idx]
            task_type = task_types[dataset_idx]

            # Process batch for this dataset
            batch_size = 10
            for i in range(batch_size):
                with self.performance_tracker.measure_latency(
                    f"batch_{dataset_id}_{i}",
                    model=model,
                    task_type=task_type.value
                ):
                    time.sleep(0.001)

                    # Generate appropriate output for task type
                    if task_type == TaskType.SENTIMENT:
                        output = {
                            "text": f"Sample text {i}",
                            "sentiment": "positive",
                            "confidence": 0.85,
                            "reasoning": "Analysis shows positive sentiment indicators"
                        }
                    elif task_type == TaskType.QA_SIMPLE:
                        output = {
                            "context": f"Context for question {i}",
                            "questions": [{
                                "question": "What is this?",
                                "answer": "An answer",
                                "relevance_score": 0.9
                            }]
                        }
                    else:  # REASONING
                        output = {
                            "problem": f"Problem {i}",
                            "reasoning_steps": [
                                {"step": 1, "explanation": "First, we analyze the problem"},
                                {"step": 2, "explanation": "Then we apply the solution"}
                            ],
                            "solution": "The answer",
                            "confidence": 0.9
                        }

                    validation = self.validator.validate(output, task_type)
                    assert validation.is_valid

                    # Track cost
                    tokens = 100 * (dataset_idx + 1)
                    self.cost_tracker.calculate_cost(
                        model=model,
                        token_usage={"total_tokens": tokens},
                        dataset_id=dataset_id,
                        metadata={"batch_idx": i}
                    )

                    self.performance_tracker.record_tokens_processed(
                        tokens=tokens,
                        duration_seconds=0.001,
                        model=model,
                        task_type=task_type.value
                    )

                    total_examples += 1

        # Verify all datasets were processed
        cumulative_datasets = self.cost_tracker.get_cumulative_dataset_costs()
        assert cumulative_datasets["total_datasets"] == 3
        assert cumulative_datasets["total_examples"] == 30

        # Check model diversity
        model_stats = self.cost_tracker.get_model_stats()
        assert len(model_stats) == 3

        # Verify performance across task types
        for task_type in task_types:
            task_perf = self.performance_tracker.get_task_performance(task_type.value)
            assert task_perf["total_requests"] == 10

    def test_performance_cost_correlation(self):
        """Test correlation between performance metrics and costs."""

        session_id = "perf-cost-session"

        # Fast, cheap model
        fast_model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        with self.performance_tracker.measure_latency("fast_op", model=fast_model):
            time.sleep(0.01)
            tokens = 100
            self.cost_tracker.calculate_cost(
                fast_model,
                {"total_tokens": tokens},
                session_id=session_id
            )
            self.performance_tracker.record_tokens_processed(
                tokens, 0.01, model=fast_model
            )

        # Slow, expensive model
        slow_model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        with self.performance_tracker.measure_latency("slow_op", model=slow_model):
            time.sleep(0.02)
            tokens = 100
            self.cost_tracker.calculate_cost(
                slow_model,
                {"total_tokens": tokens},
                session_id=session_id
            )
            self.performance_tracker.record_tokens_processed(
                tokens, 0.02, model=slow_model
            )

        # Compare costs
        fast_model_cost = self.cost_tracker.get_model_stats()[fast_model]["total_cost_usd"]
        slow_model_cost = self.cost_tracker.get_model_stats()[slow_model]["total_cost_usd"]
        assert slow_model_cost > fast_model_cost  # 70B should cost more than 8B

        # Compare performance
        fast_perf = self.performance_tracker.get_model_performance(fast_model)
        slow_perf = self.performance_tracker.get_model_performance(slow_model)
        assert fast_perf["latency_stats"]["mean_ms"] < slow_perf["latency_stats"]["mean_ms"]

    def test_export_comprehensive_report(self):
        """Test exporting comprehensive reports from all components."""

        # Generate some test data
        for i in range(3):
            model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
            session_id = f"session-{i}"
            dataset_id = f"dataset-{i}"

            with self.performance_tracker.measure_latency(f"op-{i}", model=model):
                time.sleep(0.001)

                output = {
                    "text": f"Text {i}",
                    "sentiment": "positive",
                    "confidence": 0.9,
                    "reasoning": f"Clear reasoning for example {i}"
                }

                validation = self.validator.validate(output, TaskType.SENTIMENT)

                self.cost_tracker.calculate_cost(
                    model,
                    {"total_tokens": 200},
                    session_id=session_id,
                    dataset_id=dataset_id
                )

        # Export reports
        cost_report = json.loads(self.cost_tracker.export_cost_report())
        perf_report = json.loads(self.performance_tracker.export_metrics())

        # Verify report contents
        assert "summary" in cost_report
        assert cost_report["summary"]["total_entries"] == 3

        assert "overall_stats" in perf_report
        # Performance tracker counts tokens processed, not latency measurements
        assert len(self.performance_tracker.metrics_history) >= 3

    def test_validation_impact_on_costs(self):
        """Test how validation failures impact cost tracking."""

        dataset_id = "validation-test"
        valid_examples = 0
        invalid_examples = 0

        for i in range(10):
            # Generate output that may be valid or invalid
            is_valid = i % 3 != 0  # Every 3rd example is invalid

            if is_valid:
                output = {
                    "text": f"Valid text {i}",
                    "sentiment": "positive",
                    "confidence": 0.9,
                    "reasoning": "Good reasoning here with sufficient detail"
                }
                valid_examples += 1
            else:
                output = {
                    "text": "",  # Invalid: empty text
                    "sentiment": "invalid",  # Invalid sentiment
                    # Missing required fields
                }
                invalid_examples += 1

            validation = self.validator.validate(output, TaskType.SENTIMENT)

            # Track cost regardless of validation
            tokens = 150 if is_valid else 50  # Invalid outputs use fewer tokens
            self.cost_tracker.calculate_cost(
                "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                {"total_tokens": tokens},
                dataset_id=dataset_id,
                metadata={
                    "example_id": f"ex-{i}",
                    "valid": validation.is_valid
                }
            )

        # Analyze cost difference
        dataset_cost = self.cost_tracker.get_dataset_cost(dataset_id)
        assert dataset_cost["example_count"] == 10

        # Calculate average cost per valid vs invalid
        all_entries = self.cost_tracker.dataset_costs[dataset_id]
        valid_costs = [e.cost_usd for e in all_entries if e.metadata.get("valid", False)]
        invalid_costs = [e.cost_usd for e in all_entries if not e.metadata.get("valid", False)]

        if valid_costs and invalid_costs:
            avg_valid_cost = sum(valid_costs) / len(valid_costs)
            avg_invalid_cost = sum(invalid_costs) / len(invalid_costs)
            # Valid examples should cost more (more tokens)
            assert avg_valid_cost > avg_invalid_cost

    def test_real_world_scenario(self):
        """Simulate a real-world usage scenario with multiple sessions and datasets."""

        # Simulate multiple users/sessions
        sessions = ["user-session-1", "user-session-2", "user-session-3"]

        for session_id in sessions:
            # Each session works on different datasets
            for dataset_num in range(2):
                dataset_id = f"{session_id}-dataset-{dataset_num}"

                # Choose task and model based on requirements
                if dataset_num == 0:
                    task_type = TaskType.SENTIMENT
                    model = self.cost_tracker.get_optimal_model_for_task("sentiment")
                else:
                    task_type = TaskType.QA_COMPLEX
                    model = self.cost_tracker.get_optimal_model_for_task("qa_complex")

                # Generate batch of examples
                for i in range(5):
                    operation_id = f"{session_id}-{dataset_id}-{i}"

                    # Start tracking
                    start_time = self.performance_tracker.start_operation(operation_id)

                    # Simulate processing
                    time.sleep(0.005)

                    # Generate output based on task
                    if task_type == TaskType.SENTIMENT:
                        output = {
                            "text": f"Example text for {operation_id}",
                            "sentiment": "positive",
                            "confidence": 0.88,
                            "reasoning": f"Detailed analysis shows positive sentiment indicators"
                        }
                    else:
                        output = {
                            "context": f"Complex context for {operation_id}",
                            "questions": [{
                                "question": "What is the main topic?",
                                "answer": "The main topic is testing",
                                "difficulty": "medium",
                                "reasoning_required": True
                            }],
                            "relevance_scores": [0.92]
                        }

                    # Validate
                    validation = self.validator.validate(output, task_type)

                    # Calculate tokens based on complexity
                    tokens = 200 if task_type == TaskType.SENTIMENT else 500

                    # End operation and track metrics
                    duration = self.performance_tracker.end_operation(
                        operation_id,
                        tokens=tokens,
                        model=model,
                        task_type=task_type.value,
                        success=validation.is_valid
                    )

                    # Track cost
                    self.cost_tracker.calculate_cost(
                        model,
                        {"total_tokens": tokens},
                        session_id=session_id,
                        dataset_id=dataset_id,
                        metadata={
                            "task_type": task_type.value,
                            "valid": validation.is_valid,
                            "validation_score": validation.score
                        }
                    )

        # Verify comprehensive tracking
        all_sessions = self.cost_tracker.get_cumulative_session_costs()
        assert all_sessions["total_sessions"] == 3

        all_datasets = self.cost_tracker.get_cumulative_dataset_costs()
        assert all_datasets["total_datasets"] == 6  # 3 sessions * 2 datasets each

        overall_stats = self.performance_tracker.get_overall_stats()
        assert overall_stats["total_requests"] == 30  # 3 sessions * 2 datasets * 5 examples

        # Check cost optimization
        model_stats = self.cost_tracker.get_model_stats()
        # Should have used both 8B and 70B models
        assert len(model_stats) >= 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])