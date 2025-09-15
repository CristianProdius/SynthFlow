import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pytest
import json
from datetime import datetime
from backend.services.tracking.cost_tracker import CostTracker, TokenUsage, CostEntry


class TestCostTracker:

    def setup_method(self):
        self.tracker = CostTracker()

    def test_initialization(self):
        assert self.tracker.total_cost_usd == 0.0
        assert len(self.tracker.cost_history) == 0
        assert len(self.tracker.session_costs) == 0
        assert len(self.tracker.dataset_costs) == 0

    def test_calculate_basic_cost(self):
        model = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        token_usage = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150
        }

        cost = self.tracker.calculate_cost(model, token_usage)

        expected_cost = (150 / 1_000_000) * 0.18
        assert abs(cost - expected_cost) < 0.0001
        assert self.tracker.total_cost_usd == cost
        assert len(self.tracker.cost_history) == 1

    def test_calculate_cost_with_session(self):
        model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        token_usage = {
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "total_tokens": 700
        }
        session_id = "test-session-123"

        cost = self.tracker.calculate_cost(
            model, token_usage, session_id=session_id
        )

        expected_cost = (700 / 1_000_000) * 0.88
        assert abs(cost - expected_cost) < 0.0001
        assert session_id in self.tracker.session_costs
        assert len(self.tracker.session_costs[session_id]) == 1

    def test_calculate_cost_with_dataset(self):
        model = "mistralai/Mixtral-8x7B-Instruct-v0.1"
        token_usage = {"total_tokens": 1000}
        dataset_id = "dataset-001"

        cost = self.tracker.calculate_cost(
            model, token_usage, dataset_id=dataset_id
        )

        expected_cost = (1000 / 1_000_000) * 0.60
        assert abs(cost - expected_cost) < 0.0001
        assert dataset_id in self.tracker.dataset_costs
        assert len(self.tracker.dataset_costs[dataset_id]) == 1

    def test_get_session_cost(self):
        session_id = "session-test"

        # Add multiple costs to session
        for i in range(3):
            self.tracker.calculate_cost(
                "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                {"total_tokens": 100},
                session_id=session_id
            )

        session_cost = self.tracker.get_session_cost(session_id)

        assert session_cost["session_id"] == session_id
        assert session_cost["entry_count"] == 3
        assert session_cost["total_tokens"] == 300
        expected_total = 3 * (100 / 1_000_000) * 0.18
        assert abs(session_cost["total_cost_usd"] - expected_total) < 0.0001

    def test_get_dataset_cost(self):
        dataset_id = "dataset-test"

        # Add costs with example metadata
        for i in range(5):
            self.tracker.calculate_cost(
                "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                {"total_tokens": 200},
                dataset_id=dataset_id,
                metadata={"example_id": f"ex-{i}"}
            )

        dataset_cost = self.tracker.get_dataset_cost(dataset_id)

        assert dataset_cost["dataset_id"] == dataset_id
        assert dataset_cost["example_count"] == 5
        assert dataset_cost["total_tokens"] == 1000
        expected_total = 5 * (200 / 1_000_000) * 0.18
        assert abs(dataset_cost["total_cost_usd"] - expected_total) < 0.0001
        assert abs(dataset_cost["cost_per_example"] - (expected_total / 5)) < 0.0001

    def test_cumulative_session_costs(self):
        # Create multiple sessions
        for session_num in range(3):
            session_id = f"session-{session_num}"
            for _ in range(2):
                self.tracker.calculate_cost(
                    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    {"total_tokens": 100},
                    session_id=session_id
                )

        cumulative = self.tracker.get_cumulative_session_costs()

        assert cumulative["total_sessions"] == 3
        assert cumulative["total_tokens"] == 600
        expected_total = 6 * (100 / 1_000_000) * 0.18
        assert abs(cumulative["total_cost_usd"] - expected_total) < 0.0001

    def test_cumulative_dataset_costs(self):
        # Create multiple datasets
        for dataset_num in range(2):
            dataset_id = f"dataset-{dataset_num}"
            for i in range(3):
                self.tracker.calculate_cost(
                    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    {"total_tokens": 150},
                    dataset_id=dataset_id,
                    metadata={"example_id": f"ex-{i}"}
                )

        cumulative = self.tracker.get_cumulative_dataset_costs()

        assert cumulative["total_datasets"] == 2
        assert cumulative["total_examples"] == 6
        assert cumulative["total_tokens"] == 900

    def test_model_stats(self):
        # Use different models
        models = [
            ("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", 100),
            ("meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo", 200),
            ("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", 150)
        ]

        for model, tokens in models:
            self.tracker.calculate_cost(model, {"total_tokens": tokens})

        stats = self.tracker.get_model_stats()

        assert "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo" in stats
        assert stats["meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"]["call_count"] == 2
        assert stats["meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"]["total_tokens"] == 250

    def test_optimal_model_for_task(self):
        assert self.tracker.get_optimal_model_for_task("sentiment") == \
               "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        assert self.tracker.get_optimal_model_for_task("qa_complex") == \
               "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        assert self.tracker.get_optimal_model_for_task("instruction") == \
               "mistralai/Mixtral-8x7B-Instruct-v0.1"

    def test_estimate_batch_cost(self):
        model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        estimate = self.tracker.estimate_batch_cost(
            model=model,
            estimated_tokens_per_example=500,
            batch_size=100
        )

        assert estimate["batch_size"] == 100
        assert estimate["estimated_tokens"] == 50000
        expected_cost = (50000 / 1_000_000) * 0.88
        assert abs(estimate["estimated_cost_usd"] - expected_cost) < 0.0001

    def test_cost_summary(self):
        # Add various costs
        self.tracker.calculate_cost(
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            {"total_tokens": 1000},
            session_id="s1",
            dataset_id="d1"
        )

        summary = self.tracker.get_cost_summary()

        assert summary["total_entries"] == 1
        assert summary["total_tokens"] == 1000
        assert "model_stats" in summary
        assert summary["session_summary"]["count"] == 1
        assert summary["dataset_summary"]["count"] == 1

    def test_reset_tracker(self):
        # Add some data
        self.tracker.calculate_cost(
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            {"total_tokens": 100}
        )

        assert self.tracker.total_cost_usd > 0
        assert len(self.tracker.cost_history) > 0

        self.tracker.reset_tracker()

        assert self.tracker.total_cost_usd == 0
        assert len(self.tracker.cost_history) == 0
        assert len(self.tracker.session_costs) == 0

    def test_reset_session(self):
        session_id = "test-session"
        self.tracker.calculate_cost(
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            {"total_tokens": 100},
            session_id=session_id
        )

        assert session_id in self.tracker.session_costs

        self.tracker.reset_session(session_id)

        assert session_id not in self.tracker.session_costs

    def test_export_cost_report(self):
        # Add some test data
        self.tracker.calculate_cost(
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            {"total_tokens": 500},
            session_id="s1",
            dataset_id="d1"
        )

        report_json = self.tracker.export_cost_report()
        report = json.loads(report_json)

        assert "summary" in report
        assert "sessions" in report
        assert "datasets" in report
        assert "model_costs" in report
        assert report["history_entries"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])