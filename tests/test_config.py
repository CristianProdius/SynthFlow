"""
Tests for configuration management.
"""

import pytest
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from unittest.mock import patch
from backend.config import (
    Settings,
    ModelConfig,
    DSPyConfig,
    ValidationConfig,
    Environment,
    LogLevel,
    TaskType,
    get_settings,
    reload_settings
)


class TestSettings:
    """Test Settings configuration."""

    def test_default_settings(self):
        """Test that default settings are loaded correctly."""
        settings = Settings(together_api_key="test-key")

        assert settings.environment == Environment.DEVELOPMENT
        assert settings.log_level == LogLevel.INFO
        assert settings.database_url == "sqlite:///./synthflow.db"
        assert settings.api_port == 8000

    def test_environment_override(self):
        """Test that environment variables override defaults."""
        with patch.dict(os.environ, {
            "TOGETHER_API_KEY": "env-test-key",
            "ENVIRONMENT": "production",
            "API_PORT": "9000"
        }):
            settings = Settings()
            assert settings.together_api_key == "env-test-key"
            assert settings.environment == Environment.PRODUCTION
            assert settings.api_port == 9000

    def test_is_production_property(self):
        """Test is_production property."""
        settings = Settings(
            together_api_key="test",
            environment=Environment.PRODUCTION
        )
        assert settings.is_production is True
        assert settings.is_development is False

    def test_is_development_property(self):
        """Test is_development property."""
        settings = Settings(
            together_api_key="test",
            environment=Environment.DEVELOPMENT
        )
        assert settings.is_development is True
        assert settings.is_production is False

    def test_path_creation(self):
        """Test that directories are created automatically."""
        test_dir = Path("./test_data_dir")
        settings = Settings(
            together_api_key="test",
            data_dir=test_dir
        )

        assert test_dir.exists()
        # Cleanup
        test_dir.rmdir()

    def test_model_defaults(self):
        """Test default model configurations."""
        settings = Settings(together_api_key="test")

        assert settings.together_model_fast == "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        assert settings.together_model_balanced == "meta-llama/Llama-3.2-11B-Vision-Instruct"
        assert settings.together_model_quality == "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"


class TestModelConfig:
    """Test ModelConfig functionality."""

    def test_get_model_for_task(self):
        """Test task-specific model selection."""
        assert ModelConfig.get_model_for_task(TaskType.SENTIMENT) == \
               "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        assert ModelConfig.get_model_for_task(TaskType.QA_COMPLEX) == \
               "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"

        assert ModelConfig.get_model_for_task(TaskType.INSTRUCTION) == \
               "mistralai/Mixtral-8x7B-Instruct-v0.1"

    def test_get_cost_calculation(self):
        """Test cost calculation for different models."""
        # 8B model
        cost_8b = ModelConfig.get_cost(
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            1000
        )
        assert abs(cost_8b - 0.00018) < 0.000001

        # 70B model
        cost_70b = ModelConfig.get_cost(
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            1000
        )
        assert abs(cost_70b - 0.00088) < 0.000001

        # Mixtral model
        cost_mixtral = ModelConfig.get_cost(
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
            1000
        )
        assert abs(cost_mixtral - 0.0006) < 0.000001

    def test_get_model_by_alias(self):
        """Test model alias resolution."""
        assert ModelConfig.get_model_by_alias("8b-turbo") == \
               "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

        assert ModelConfig.get_model_by_alias("70b-turbo") == \
               "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"

        # Unknown alias returns as-is
        assert ModelConfig.get_model_by_alias("unknown") == "unknown"

    def test_get_cheapest_model(self):
        """Test getting the cheapest model."""
        cheapest = ModelConfig.get_cheapest_model()
        assert cheapest in [
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "meta-llama/Llama-3.2-11B-Vision-Instruct"
        ]

    def test_get_fastest_model(self):
        """Test getting the fastest model."""
        fastest = ModelConfig.get_fastest_model()
        assert ModelConfig.CAPABILITIES[fastest]["speed"] == "fast"

    def test_get_highest_quality_model(self):
        """Test getting the highest quality model."""
        best = ModelConfig.get_highest_quality_model()
        assert ModelConfig.CAPABILITIES[best]["quality"] == "excellent"

    def test_estimate_cost(self):
        """Test batch cost estimation."""
        estimate = ModelConfig.estimate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            examples=100,
            avg_tokens_per_example=500
        )

        assert estimate["examples"] == 100
        assert estimate["total_tokens"] == 50000
        expected_cost = (50000 / 1_000_000) * 0.18
        assert abs(estimate["estimated_cost_usd"] - expected_cost) < 0.000001
        assert abs(estimate["cost_per_example"] - (expected_cost / 100)) < 0.000001

    def test_model_capabilities(self):
        """Test model capabilities lookup."""
        caps_8b = ModelConfig.CAPABILITIES["meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"]
        assert caps_8b["speed"] == "fast"
        assert caps_8b["supports_vision"] is False

        caps_vision = ModelConfig.CAPABILITIES["meta-llama/Llama-3.2-11B-Vision-Instruct"]
        assert caps_vision["supports_vision"] is True

        caps_70b = ModelConfig.CAPABILITIES["meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"]
        assert caps_70b["quality"] == "excellent"

    def test_default_params(self):
        """Test default generation parameters."""
        params_8b = ModelConfig.DEFAULT_PARAMS["meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"]
        assert params_8b["temperature"] == 0.7
        assert params_8b["max_tokens"] == 2000

        params_70b = ModelConfig.DEFAULT_PARAMS["meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"]
        assert params_70b["temperature"] == 0.6
        assert params_70b["max_tokens"] == 4000


class TestDSPyConfig:
    """Test DSPy configuration."""

    def test_metric_weights(self):
        """Test metric weights configuration."""
        weights = DSPyConfig.METRIC_WEIGHTS
        assert weights["accuracy"] == 0.5
        assert weights["diversity"] == 0.3
        assert weights["format_compliance"] == 0.2

        # Weights should sum to 1.0
        assert sum(weights.values()) == 1.0

    def test_optimization_settings(self):
        """Test task-specific optimization settings."""
        sentiment_settings = DSPyConfig.OPTIMIZATION_SETTINGS[TaskType.SENTIMENT]
        assert sentiment_settings["max_bootstrapped_demos"] == 8
        assert sentiment_settings["max_labeled_demos"] == 20
        assert sentiment_settings["teacher_model"] == "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"

        reasoning_settings = DSPyConfig.OPTIMIZATION_SETTINGS[TaskType.REASONING]
        assert reasoning_settings["max_rounds"] == 5
        assert reasoning_settings["max_labeled_demos"] == 30

    def test_module_levels(self):
        """Test module progression levels."""
        levels = DSPyConfig.MODULE_LEVELS
        assert levels["basic"] == "dspy.Predict"
        assert levels["better"] == "dspy.ChainOfThought"
        assert levels["best"] == "dspy.ReAct"
        assert levels["typed"] == "dspy.TypedPredictor"

    def test_retry_config(self):
        """Test retry configuration."""
        retry = DSPyConfig.RETRY_CONFIG
        assert retry["max_retries"] == 3
        assert retry["initial_delay"] == 1.0
        assert retry["exponential_base"] == 2
        assert retry["jitter"] is True


class TestValidationConfig:
    """Test validation configuration."""

    def test_validation_levels(self):
        """Test validation level configurations."""
        strict = ValidationConfig.VALIDATION_LEVELS["strict"]
        assert strict["min_confidence"] == 0.85
        assert strict["min_reasoning_length"] == 100
        assert strict["require_all_fields"] is True

        lenient = ValidationConfig.VALIDATION_LEVELS["lenient"]
        assert lenient["min_confidence"] == 0.50
        assert lenient["require_all_fields"] is False

    def test_task_validation_rules(self):
        """Test task-specific validation rules."""
        sentiment_rules = ValidationConfig.TASK_VALIDATION[TaskType.SENTIMENT]
        assert "sentiment" in sentiment_rules["required_fields"]
        assert sentiment_rules["valid_sentiments"] == ["positive", "negative", "neutral"]
        assert sentiment_rules["confidence_range"] == (0.0, 1.0)

        qa_rules = ValidationConfig.TASK_VALIDATION[TaskType.QA_COMPLEX]
        assert qa_rules["require_reasoning"] is True
        assert qa_rules["min_questions"] == 1
        assert qa_rules["max_questions"] == 10

        conversation_rules = ValidationConfig.TASK_VALIDATION[TaskType.CONVERSATION]
        assert conversation_rules["require_alternating_speakers"] is True
        assert conversation_rules["min_turns"] == 2


class TestConfigSingleton:
    """Test configuration singleton behavior."""

    def test_get_settings_singleton(self):
        """Test that get_settings returns the same instance."""
        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2

    def test_reload_settings(self):
        """Test that reload_settings creates a new instance."""
        original = get_settings()
        reloaded = reload_settings()

        assert reloaded is not original
        # But subsequent calls return the new instance
        assert get_settings() is reloaded


class TestConfigIntegration:
    """Test configuration integration scenarios."""

    def test_model_selection_for_task(self):
        """Test complete model selection flow for a task."""
        task = TaskType.QA_COMPLEX

        # Get model for task
        model = ModelConfig.get_model_for_task(task)
        assert model == "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"

        # Get cost for 1000 tokens
        cost = ModelConfig.get_cost(model, 1000)
        assert cost == 0.00088

        # Get optimization settings
        opt_settings = DSPyConfig.OPTIMIZATION_SETTINGS[task]
        assert opt_settings["teacher_model"] == model

        # Get validation rules
        validation_rules = ValidationConfig.TASK_VALIDATION[task]
        assert validation_rules["require_reasoning"] is True

    def test_cost_comparison_across_models(self):
        """Test cost comparison for different model selections."""
        tokens = 10000

        costs = {}
        for task in TaskType:
            model = ModelConfig.get_model_for_task(task)
            cost = ModelConfig.get_cost(model, tokens)
            costs[task.value] = cost

        # Simple tasks should be cheaper than complex
        assert costs["sentiment"] < costs["qa_complex"]
        assert costs["qa_simple"] < costs["reasoning"]

    def test_environment_based_configuration(self):
        """Test configuration changes based on environment."""
        # Development settings
        dev_settings = Settings(
            together_api_key="test",
            environment=Environment.DEVELOPMENT
        )
        assert dev_settings.is_development
        assert dev_settings.log_level == LogLevel.INFO

        # Production settings
        prod_settings = Settings(
            together_api_key="test",
            environment=Environment.PRODUCTION,
            log_level=LogLevel.WARNING
        )
        assert prod_settings.is_production
        assert prod_settings.log_level == LogLevel.WARNING


if __name__ == "__main__":
    pytest.main([__file__, "-v"])