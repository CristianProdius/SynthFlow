"""
Cost calculation tests to verify accuracy for different models and token counts.
Tests edge cases and cumulative tracking.
"""

import pytest
from unittest.mock import Mock, patch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import math
from decimal import Decimal
from datetime import datetime, timedelta

from backend.services.tracking.cost_tracker import CostTracker, TokenUsage, CostEntry


class TestCostAccuracy:
    """Test cost calculation accuracy for different models."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = CostTracker()

    def test_8b_model_cost_calculation(self):
        """Test cost calculation for 8B model."""
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        # Test various token counts
        test_cases = [
            (100, 0.000018),      # 100 tokens
            (1000, 0.00018),      # 1K tokens
            (10000, 0.0018),      # 10K tokens
            (100000, 0.018),      # 100K tokens
            (1000000, 0.18),      # 1M tokens
        ]

        for tokens, expected_cost in test_cases:
            cost = self.tracker.calculate_cost(
                model=model,
                token_usage={"total_tokens": tokens}
            )
            assert abs(cost - expected_cost) < 0.000001, f"Failed for {tokens} tokens"

    def test_70b_model_cost_calculation(self):
        """Test cost calculation for 70B model."""
        model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"

        test_cases = [
            (100, 0.000088),      # 100 tokens
            (1000, 0.00088),      # 1K tokens
            (10000, 0.0088),      # 10K tokens
            (100000, 0.088),      # 100K tokens
            (1000000, 0.88),      # 1M tokens
        ]

        for tokens, expected_cost in test_cases:
            cost = self.tracker.calculate_cost(
                model=model,
                token_usage={"total_tokens": tokens}
            )
            assert abs(cost - expected_cost) < 0.000001, f"Failed for {tokens} tokens"

    def test_mixtral_model_cost_calculation(self):
        """Test cost calculation for Mixtral model."""
        model = "mistralai/Mixtral-8x7B-Instruct-v0.1"

        test_cases = [
            (100, 0.00006),       # 100 tokens
            (1000, 0.0006),       # 1K tokens
            (10000, 0.006),       # 10K tokens
            (100000, 0.06),       # 100K tokens
            (1000000, 0.60),      # 1M tokens
        ]

        for tokens, expected_cost in test_cases:
            cost = self.tracker.calculate_cost(
                model=model,
                token_usage={"total_tokens": tokens}
            )
            assert abs(cost - expected_cost) < 0.000001, f"Failed for {tokens} tokens"

    def test_vision_model_cost_calculation(self):
        """Test cost calculation for Vision model."""
        model = "meta-llama/Llama-3.2-11B-Vision-Instruct"

        # Vision model has same cost as 8B model in our setup
        test_cases = [
            (100, 0.000018),
            (1000, 0.00018),
            (10000, 0.0018),
        ]

        for tokens, expected_cost in test_cases:
            cost = self.tracker.calculate_cost(
                model=model,
                token_usage={"total_tokens": tokens}
            )
            assert abs(cost - expected_cost) < 0.000001, f"Failed for {tokens} tokens"

    def test_split_token_usage(self):
        """Test cost calculation with split prompt and completion tokens."""
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        # Test that prompt + completion = total
        token_usage = {
            "prompt_tokens": 150,
            "completion_tokens": 350,
            "total_tokens": 500
        }

        cost = self.tracker.calculate_cost(model, token_usage)
        expected_cost = (500 / 1_000_000) * 0.18
        assert abs(cost - expected_cost) < 0.000001

    def test_floating_point_precision(self):
        """Test handling of floating point precision in cost calculations."""
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        # Test with fractional tokens (shouldn't happen but test anyway)
        weird_token_counts = [
            333,    # Produces repeating decimal
            777,    # Another repeating decimal
            12345,  # Large odd number
        ]

        for tokens in weird_token_counts:
            cost = self.tracker.calculate_cost(
                model=model,
                token_usage={"total_tokens": tokens}
            )
            # Verify cost is calculated correctly
            expected = (tokens / 1_000_000) * 0.18
            assert abs(cost - expected) < 0.000001


class TestEdgeCases:
    """Test edge cases in cost tracking."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = CostTracker()

    def test_zero_tokens(self):
        """Test handling of zero tokens."""
        cost = self.tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage={"total_tokens": 0}
        )
        assert cost == 0.0

    def test_negative_tokens(self):
        """Test handling of negative tokens (should raise error)."""
        with pytest.raises(ValueError):
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": -100}
            )

    def test_missing_token_fields(self):
        """Test handling of missing token fields."""
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        # Only total_tokens provided
        cost1 = self.tracker.calculate_cost(
            model=model,
            token_usage={"total_tokens": 100}
        )
        assert cost1 > 0

        # Missing total_tokens but has prompt and completion
        cost2 = self.tracker.calculate_cost(
            model=model,
            token_usage={
                "prompt_tokens": 50,
                "completion_tokens": 50
            }
        )
        assert cost2 > 0
        assert abs(cost1 - cost2) < 0.000001

    def test_unknown_model(self):
        """Test handling of unknown model."""
        # Should use default cost
        cost = self.tracker.calculate_cost(
            model="unknown/model-name",
            token_usage={"total_tokens": 1000}
        )
        # Should use default rate (0.18)
        expected = (1000 / 1_000_000) * 0.18
        assert abs(cost - expected) < 0.000001

    def test_extremely_large_token_count(self):
        """Test handling of extremely large token counts."""
        model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"

        # 10 million tokens (very large batch)
        large_tokens = 10_000_000
        cost = self.tracker.calculate_cost(
            model=model,
            token_usage={"total_tokens": large_tokens}
        )
        expected = (large_tokens / 1_000_000) * 0.88
        assert abs(cost - expected) < 0.01  # Allow small margin for large numbers

    def test_very_small_token_count(self):
        """Test handling of very small token counts."""
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        # Just 1 token
        cost = self.tracker.calculate_cost(
            model=model,
            token_usage={"total_tokens": 1}
        )
        expected = (1 / 1_000_000) * 0.18
        assert cost > 0
        assert cost < 0.0001

    def test_none_values(self):
        """Test handling of None values."""
        with pytest.raises(TypeError):
            self.tracker.calculate_cost(
                model=None,
                token_usage={"total_tokens": 100}
            )

        with pytest.raises(TypeError):
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage=None
            )

    def test_empty_session_id(self):
        """Test handling of empty session ID."""
        cost = self.tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage={"total_tokens": 100},
            session_id=""
        )
        assert cost > 0
        # Empty session shouldn't be tracked
        assert "" not in self.tracker.session_costs

    def test_special_characters_in_ids(self):
        """Test handling of special characters in IDs."""
        special_ids = [
            "session-with-spaces and tabs",
            "session/with/slashes",
            "session\\with\\backslashes",
            "session:with:colons",
            "session|with|pipes",
            "unicode-😀-emoji",
        ]

        for session_id in special_ids:
            cost = self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": 100},
                session_id=session_id
            )
            assert cost > 0
            assert session_id in self.tracker.session_costs


class TestCumulativeTracking:
    """Test cumulative cost tracking across sessions and datasets."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = CostTracker()

    def test_cumulative_across_models(self):
        """Test cumulative tracking across different models."""
        models = [
            ("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", 1000, 0.18),
            ("meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo", 1000, 0.88),
            ("mistralai/Mixtral-8x7B-Instruct-v0.1", 1000, 0.60),
        ]

        total_expected = 0
        for model, tokens, rate_per_million in models:
            cost = self.tracker.calculate_cost(
                model=model,
                token_usage={"total_tokens": tokens}
            )
            expected = (tokens / 1_000_000) * rate_per_million
            total_expected += expected

        assert abs(self.tracker.total_cost_usd - total_expected) < 0.000001

        # Check model stats
        model_stats = self.tracker.get_model_stats()
        assert len(model_stats) == 3
        for model, tokens, rate in models:
            assert model in model_stats
            assert model_stats[model]["total_tokens"] == tokens

    def test_cumulative_session_tracking(self):
        """Test cumulative tracking across multiple sessions."""
        num_sessions = 10
        examples_per_session = 5
        tokens_per_example = 200

        for session_num in range(num_sessions):
            session_id = f"session-{session_num}"
            for example_num in range(examples_per_session):
                self.tracker.calculate_cost(
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    token_usage={"total_tokens": tokens_per_example},
                    session_id=session_id
                )

        cumulative = self.tracker.get_cumulative_session_costs()
        assert cumulative["total_sessions"] == num_sessions
        assert cumulative["total_tokens"] == num_sessions * examples_per_session * tokens_per_example

        # Calculate expected cost
        total_tokens = num_sessions * examples_per_session * tokens_per_example
        expected_cost = (total_tokens / 1_000_000) * 0.18
        assert abs(cumulative["total_cost_usd"] - expected_cost) < 0.000001

    def test_cumulative_dataset_tracking(self):
        """Test cumulative tracking across multiple datasets."""
        datasets = {
            "small-dataset": 10,     # 10 examples
            "medium-dataset": 100,   # 100 examples
            "large-dataset": 1000,   # 1000 examples
        }

        for dataset_id, num_examples in datasets.items():
            for i in range(num_examples):
                self.tracker.calculate_cost(
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    token_usage={"total_tokens": 150},
                    dataset_id=dataset_id,
                    metadata={"example_id": f"ex-{i}"}
                )

        cumulative = self.tracker.get_cumulative_dataset_costs()
        assert cumulative["total_datasets"] == 3
        assert cumulative["total_examples"] == sum(datasets.values())
        assert cumulative["total_tokens"] == sum(datasets.values()) * 150

    def test_running_average_cost(self):
        """Test calculation of running average cost."""
        # Add costs with increasing token usage
        for i in range(100):
            tokens = 100 + i * 10  # Increasing token usage
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": tokens}
            )

        summary = self.tracker.get_cost_summary()
        avg_cost = summary["average_cost_per_call"]

        # Calculate expected average
        total_tokens = sum(100 + i * 10 for i in range(100))
        total_cost = (total_tokens / 1_000_000) * 0.18
        expected_avg = total_cost / 100

        assert abs(avg_cost - expected_avg) < 0.000001

    def test_cost_by_time_period(self):
        """Test tracking costs over time periods."""
        # Add costs with different timestamps
        base_time = datetime.now()

        for day in range(7):
            timestamp = base_time - timedelta(days=day)
            # Mock the timestamp
            with patch('backend.services.tracking.cost_tracker.datetime') as mock_datetime:
                mock_datetime.now.return_value = timestamp

                for _ in range(10):
                    self.tracker.calculate_cost(
                        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                        token_usage={"total_tokens": 100}
                    )

        # All entries should be tracked
        assert len(self.tracker.cost_history) == 70

    def test_percentile_calculations(self):
        """Test percentile calculations for cost distribution."""
        # Add costs with varied token usage
        token_counts = [10, 50, 100, 200, 500, 1000, 2000, 5000, 10000]

        for tokens in token_counts * 10:  # Repeat to get more data
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": tokens}
            )

        # Get cost distribution
        costs = [entry.cost_usd for entry in self.tracker.cost_history]
        costs.sort()

        # Calculate percentiles
        p50_idx = len(costs) // 2
        p90_idx = int(len(costs) * 0.9)
        p99_idx = int(len(costs) * 0.99)

        p50 = costs[p50_idx]
        p90 = costs[p90_idx]
        p99 = costs[p99_idx]

        # P99 should be higher than P90, which should be higher than P50
        assert p99 > p90 > p50


class TestCostOptimization:
    """Test cost optimization features."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = CostTracker()

    def test_optimal_model_selection(self):
        """Test selection of optimal models for different tasks."""
        task_model_mapping = {
            "sentiment": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "qa_simple": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "qa_complex": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            "reasoning": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            "instruction": "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "conversation": "meta-llama/Llama-3.2-11B-Vision-Instruct",
            "evaluation": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        }

        for task, expected_model in task_model_mapping.items():
            optimal_model = self.tracker.get_optimal_model_for_task(task)
            assert optimal_model == expected_model

    def test_batch_cost_estimation(self):
        """Test batch cost estimation accuracy."""
        test_cases = [
            # (model, tokens_per_example, batch_size, expected_cost)
            ("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", 100, 10, 0.00018),
            ("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", 500, 100, 0.009),
            ("meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo", 1000, 50, 0.044),
            ("mistralai/Mixtral-8x7B-Instruct-v0.1", 200, 25, 0.003),
        ]

        for model, tokens_per_example, batch_size, expected_cost in test_cases:
            estimate = self.tracker.estimate_batch_cost(
                model=model,
                estimated_tokens_per_example=tokens_per_example,
                batch_size=batch_size
            )
            assert abs(estimate["estimated_cost_usd"] - expected_cost) < 0.00001

    def test_cost_comparison_between_models(self):
        """Test cost comparison between different models."""
        tokens = 10000

        # Calculate costs for each model
        costs = {}
        for model_name in self.tracker.model_costs.keys():
            cost = self.tracker.calculate_cost(
                model=model_name,
                token_usage={"total_tokens": tokens}
            )
            costs[model_name] = cost
            # Reset for next calculation
            self.tracker.reset_tracker()

        # 8B should be cheapest
        assert costs["meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"] < \
               costs["mistralai/Mixtral-8x7B-Instruct-v0.1"]

        # 70B should be most expensive
        assert costs["meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"] > \
               costs["mistralai/Mixtral-8x7B-Instruct-v0.1"]

    def test_cost_savings_tracking(self):
        """Test tracking of cost savings from optimizations."""
        # Baseline: Use expensive model
        baseline_cost = 0
        for _ in range(10):
            cost = self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
                token_usage={"total_tokens": 1000},
                dataset_id="baseline"
            )
            baseline_cost += cost

        # Optimized: Use cheaper model with similar results
        optimized_cost = 0
        for _ in range(10):
            cost = self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": 1000},
                dataset_id="optimized"
            )
            optimized_cost += cost

        # Calculate savings
        savings = baseline_cost - optimized_cost
        savings_percentage = (savings / baseline_cost) * 100

        assert savings > 0
        assert savings_percentage > 70  # Should save >70% by using 8B instead of 70B


class TestCostReporting:
    """Test cost reporting and export functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = CostTracker()

    def test_json_export(self):
        """Test JSON export of cost report."""
        # Add some test data
        for i in range(5):
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": 100 * (i + 1)},
                session_id=f"session-{i}",
                dataset_id=f"dataset-{i % 2}"
            )

        report_json = self.tracker.export_cost_report()
        report = json.loads(report_json)

        assert "summary" in report
        assert "sessions" in report
        assert "datasets" in report
        assert "model_costs" in report
        assert "timestamp" in report
        assert report["history_entries"] == 5

    def test_cost_summary_completeness(self):
        """Test that cost summary includes all necessary information."""
        # Add varied data
        models = [
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        ]

        for i in range(20):
            self.tracker.calculate_cost(
                model=models[i % 2],
                token_usage={"total_tokens": 100 + i * 50},
                session_id=f"session-{i % 3}",
                dataset_id=f"dataset-{i % 4}",
                metadata={"iteration": i}
            )

        summary = self.tracker.get_cost_summary()

        # Check all expected fields
        assert "total_cost_usd" in summary
        assert "total_tokens" in summary
        assert "total_entries" in summary
        assert "average_cost_per_call" in summary
        assert "average_tokens_per_call" in summary
        assert "model_stats" in summary
        assert "session_summary" in summary
        assert "dataset_summary" in summary

        # Verify calculations
        assert summary["total_entries"] == 20
        assert summary["session_summary"]["count"] == 3
        assert summary["dataset_summary"]["count"] == 4
        assert len(summary["model_stats"]) == 2

    def test_reset_functionality(self):
        """Test reset functionality for tracker."""
        # Add data
        self.tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage={"total_tokens": 1000},
            session_id="test-session",
            dataset_id="test-dataset"
        )

        assert self.tracker.total_cost_usd > 0
        assert len(self.tracker.cost_history) > 0

        # Reset everything
        self.tracker.reset_tracker()

        assert self.tracker.total_cost_usd == 0
        assert len(self.tracker.cost_history) == 0
        assert len(self.tracker.session_costs) == 0
        assert len(self.tracker.dataset_costs) == 0

    def test_session_reset(self):
        """Test resetting individual sessions."""
        # Add data to multiple sessions
        for i in range(3):
            session_id = f"session-{i}"
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": 100},
                session_id=session_id
            )

        assert len(self.tracker.session_costs) == 3

        # Reset one session
        self.tracker.reset_session("session-1")

        assert len(self.tracker.session_costs) == 2
        assert "session-1" not in self.tracker.session_costs
        assert "session-0" in self.tracker.session_costs
        assert "session-2" in self.tracker.session_costs


class TestCostWithMetadata:
    """Test cost tracking with metadata."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tracker = CostTracker()

    def test_metadata_storage(self):
        """Test that metadata is properly stored with cost entries."""
        metadata = {
            "task_type": "sentiment",
            "model_version": "v1.0",
            "optimization_level": "high",
            "user_id": "user-123",
            "tags": ["production", "optimized"],
        }

        self.tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage={"total_tokens": 500},
            metadata=metadata
        )

        entry = self.tracker.cost_history[-1]
        assert entry.metadata == metadata
        assert entry.metadata["task_type"] == "sentiment"
        assert "production" in entry.metadata["tags"]

    def test_filtering_by_metadata(self):
        """Test filtering cost entries by metadata."""
        # Add entries with different metadata
        for i in range(10):
            self.tracker.calculate_cost(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                token_usage={"total_tokens": 100},
                metadata={
                    "task_type": "sentiment" if i % 2 == 0 else "qa",
                    "optimized": i >= 5
                }
            )

        # Filter sentiment tasks
        sentiment_entries = [
            e for e in self.tracker.cost_history
            if e.metadata.get("task_type") == "sentiment"
        ]
        assert len(sentiment_entries) == 5

        # Filter optimized entries
        optimized_entries = [
            e for e in self.tracker.cost_history
            if e.metadata.get("optimized") == True
        ]
        assert len(optimized_entries) == 5

    def test_aggregation_by_metadata(self):
        """Test aggregating costs by metadata fields."""
        # Add entries with categories
        categories = ["development", "staging", "production"]

        for _ in range(3):
            for category in categories:
                tokens = 1000 if category == "production" else 500
                self.tracker.calculate_cost(
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    token_usage={"total_tokens": tokens},
                    metadata={"environment": category}
                )

        # Aggregate by environment
        env_costs = {}
        for entry in self.tracker.cost_history:
            env = entry.metadata.get("environment", "unknown")
            if env not in env_costs:
                env_costs[env] = 0
            env_costs[env] += entry.cost_usd

        # Production should have higher costs (more tokens)
        assert env_costs["production"] > env_costs["development"]
        assert env_costs["production"] > env_costs["staging"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])