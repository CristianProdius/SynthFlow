"""
Configuration management for SynthFlow using pydantic-settings.
Loads environment variables and defines model mappings, cost tables, and constants.
"""

from typing import Dict, Optional, Any
from enum import Enum
from pydantic import Field, validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Environment(str, Enum):
    """Application environment."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ModelProvider(str, Enum):
    """Supported model providers."""
    TOGETHER = "together"
    OPENAI = "openai"  # For future expansion
    ANTHROPIC = "anthropic"  # For future expansion


class TaskType(str, Enum):
    """Task types for model selection."""
    SENTIMENT = "sentiment"
    QA_SIMPLE = "qa_simple"
    QA_COMPLEX = "qa_complex"
    REASONING = "reasoning"
    INSTRUCTION = "instruction"
    CONVERSATION = "conversation"
    EVALUATION = "evaluation"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # API Keys
    together_api_key: str = Field(
        default="",
        description="Together.ai API key",
        alias="TOGETHER_API_KEY"
    )

    # Model Configuration
    together_model_fast: str = Field(
        default="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        description="Fast model for simple tasks",
        alias="TOGETHER_MODEL_FAST"
    )

    together_model_balanced: str = Field(
        default="meta-llama/Llama-3.2-11B-Vision-Instruct",
        description="Balanced model for moderate tasks",
        alias="TOGETHER_MODEL_BALANCED"
    )

    together_model_quality: str = Field(
        default="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        description="High-quality model for complex tasks",
        alias="TOGETHER_MODEL_QUALITY"
    )

    # Application Settings
    environment: Environment = Field(
        default=Environment.DEVELOPMENT,
        description="Application environment",
        alias="ENVIRONMENT"
    )

    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Logging level",
        alias="LOG_LEVEL"
    )

    database_url: str = Field(
        default="sqlite:///./synthflow.db",
        description="Database connection URL",
        alias="DATABASE_URL"
    )

    # API Configuration
    api_host: str = Field(
        default="0.0.0.0",
        description="API host",
        alias="API_HOST"
    )

    api_port: int = Field(
        default=8000,
        description="API port",
        alias="API_PORT"
    )

    api_workers: int = Field(
        default=1,
        description="Number of API workers",
        alias="API_WORKERS"
    )

    # Rate Limiting
    rate_limit_requests: int = Field(
        default=100,
        description="Max requests per minute",
        alias="RATE_LIMIT_REQUESTS"
    )

    rate_limit_tokens: int = Field(
        default=100000,
        description="Max tokens per minute",
        alias="RATE_LIMIT_TOKENS"
    )

    # Generation Settings
    default_temperature: float = Field(
        default=0.7,
        description="Default temperature for generation",
        alias="DEFAULT_TEMPERATURE"
    )

    default_max_tokens: int = Field(
        default=2000,
        description="Default max tokens for generation",
        alias="DEFAULT_MAX_TOKENS"
    )

    default_top_p: float = Field(
        default=0.9,
        description="Default top_p for generation",
        alias="DEFAULT_TOP_P"
    )

    # Optimization Settings
    max_bootstrapped_demos: int = Field(
        default=8,
        description="Max bootstrapped demos for DSPy optimization",
        alias="MAX_BOOTSTRAPPED_DEMOS"
    )

    max_labeled_demos: int = Field(
        default=20,
        description="Max labeled demos for DSPy optimization",
        alias="MAX_LABELED_DEMOS"
    )

    max_optimization_rounds: int = Field(
        default=3,
        description="Max rounds for DSPy optimization",
        alias="MAX_OPTIMIZATION_ROUNDS"
    )

    # Batch Processing
    batch_size: int = Field(
        default=10,
        description="Default batch size for processing",
        alias="BATCH_SIZE"
    )

    max_concurrent_requests: int = Field(
        default=5,
        description="Max concurrent API requests",
        alias="MAX_CONCURRENT_REQUESTS"
    )

    request_timeout: int = Field(
        default=30,
        description="Request timeout in seconds",
        alias="REQUEST_TIMEOUT"
    )

    # Storage Settings
    data_dir: Path = Field(
        default=Path("./data"),
        description="Data directory path",
        alias="DATA_DIR"
    )

    export_dir: Path = Field(
        default=Path("./exports"),
        description="Export directory path",
        alias="EXPORT_DIR"
    )

    checkpoint_dir: Path = Field(
        default=Path("./checkpoints"),
        description="Checkpoint directory path",
        alias="CHECKPOINT_DIR"
    )

    # Validation Settings
    min_confidence_score: float = Field(
        default=0.7,
        description="Minimum confidence score for validation",
        alias="MIN_CONFIDENCE_SCORE"
    )

    min_reasoning_length: int = Field(
        default=50,
        description="Minimum reasoning text length",
        alias="MIN_REASONING_LENGTH"
    )

    @validator("together_api_key")
    def validate_api_key(cls, v):
        """Validate that API key is provided."""
        if not v and cls.model_config.get("validate_assignment", True):
            raise ValueError("TOGETHER_API_KEY must be provided")
        return v

    @validator("data_dir", "export_dir", "checkpoint_dir")
    def create_directories(cls, v):
        """Create directories if they don't exist."""
        if isinstance(v, Path):
            v.mkdir(parents=True, exist_ok=True)
        return v

    @property
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.environment == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        """Check if running in development."""
        return self.environment == Environment.DEVELOPMENT


class ModelConfig:
    """
    Model configuration with mappings and cost tables.
    Based on CLAUDE.md specifications.
    """

    # Model names mapped to Together.ai format
    MODELS = {
        "8b-turbo": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "11b-vision": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "70b-turbo": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        "mixtral-8x7b": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    }

    # Task-optimized model selection
    TASK_MODELS = {
        TaskType.SENTIMENT: "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        TaskType.QA_SIMPLE: "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        TaskType.QA_COMPLEX: "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        TaskType.REASONING: "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        TaskType.INSTRUCTION: "mistralai/Mixtral-8x7B-Instruct-v0.1",
        TaskType.CONVERSATION: "meta-llama/Llama-3.2-11B-Vision-Instruct",
        TaskType.EVALUATION: "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    }

    # Cost per million tokens in USD
    COST_PER_MILLION = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
        "meta-llama/Llama-3.2-11B-Vision-Instruct": 0.18,
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
        "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
    }

    # Model capabilities
    CAPABILITIES = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": {
            "max_tokens": 16384,
            "supports_functions": False,
            "supports_vision": False,
            "speed": "fast",
            "quality": "good"
        },
        "meta-llama/Llama-3.2-11B-Vision-Instruct": {
            "max_tokens": 16384,
            "supports_functions": False,
            "supports_vision": True,
            "speed": "fast",
            "quality": "good"
        },
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": {
            "max_tokens": 16384,
            "supports_functions": False,
            "supports_vision": False,
            "speed": "moderate",
            "quality": "excellent"
        },
        "mistralai/Mixtral-8x7B-Instruct-v0.1": {
            "max_tokens": 32768,
            "supports_functions": False,
            "supports_vision": False,
            "speed": "moderate",
            "quality": "very_good"
        },
    }

    # Default generation parameters per model
    DEFAULT_PARAMS = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 2000,
            "repetition_penalty": 1.1
        },
        "meta-llama/Llama-3.2-11B-Vision-Instruct": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 2000,
            "repetition_penalty": 1.1
        },
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": {
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 4000,
            "repetition_penalty": 1.05
        },
        "mistralai/Mixtral-8x7B-Instruct-v0.1": {
            "temperature": 0.8,
            "top_p": 0.95,
            "max_tokens": 3000,
            "repetition_penalty": 1.0
        },
    }

    @classmethod
    def get_model_for_task(cls, task: TaskType) -> str:
        """Get optimal model for a specific task."""
        return cls.TASK_MODELS.get(task, cls.MODELS["8b-turbo"])

    @classmethod
    def get_cost(cls, model: str, tokens: int) -> float:
        """Calculate cost for token usage."""
        rate = cls.COST_PER_MILLION.get(model, 0.18)  # Default to 8B cost
        return (tokens / 1_000_000) * rate

    @classmethod
    def get_model_by_alias(cls, alias: str) -> str:
        """Get full model name from alias."""
        return cls.MODELS.get(alias, alias)

    @classmethod
    def get_cheapest_model(cls) -> str:
        """Get the cheapest available model."""
        return min(cls.COST_PER_MILLION.items(), key=lambda x: x[1])[0]

    @classmethod
    def get_fastest_model(cls) -> str:
        """Get the fastest available model."""
        for model, caps in cls.CAPABILITIES.items():
            if caps["speed"] == "fast":
                return model
        return cls.MODELS["8b-turbo"]

    @classmethod
    def get_highest_quality_model(cls) -> str:
        """Get the highest quality model."""
        for model, caps in cls.CAPABILITIES.items():
            if caps["quality"] == "excellent":
                return model
        return cls.MODELS["70b-turbo"]

    @classmethod
    def estimate_cost(
        cls,
        model: str,
        examples: int,
        avg_tokens_per_example: int = 500
    ) -> Dict[str, Any]:
        """Estimate cost for a batch of examples."""
        total_tokens = examples * avg_tokens_per_example
        cost = cls.get_cost(model, total_tokens)

        return {
            "model": model,
            "examples": examples,
            "avg_tokens_per_example": avg_tokens_per_example,
            "total_tokens": total_tokens,
            "estimated_cost_usd": cost,
            "cost_per_example": cost / examples if examples > 0 else 0
        }


class DSPyConfig:
    """
    DSPy-specific configuration for optimization and programs.
    """

    # Optimization metrics weights
    METRIC_WEIGHTS = {
        "accuracy": 0.5,
        "diversity": 0.3,
        "format_compliance": 0.2
    }

    # Task-specific optimization settings
    OPTIMIZATION_SETTINGS = {
        TaskType.SENTIMENT: {
            "max_bootstrapped_demos": 8,
            "max_labeled_demos": 20,
            "max_rounds": 3,
            "teacher_model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        },
        TaskType.QA_SIMPLE: {
            "max_bootstrapped_demos": 6,
            "max_labeled_demos": 15,
            "max_rounds": 2,
            "teacher_model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        },
        TaskType.QA_COMPLEX: {
            "max_bootstrapped_demos": 10,
            "max_labeled_demos": 25,
            "max_rounds": 4,
            "teacher_model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        },
        TaskType.REASONING: {
            "max_bootstrapped_demos": 10,
            "max_labeled_demos": 30,
            "max_rounds": 5,
            "teacher_model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        },
        TaskType.INSTRUCTION: {
            "max_bootstrapped_demos": 8,
            "max_labeled_demos": 20,
            "max_rounds": 3,
            "teacher_model": "mistralai/Mixtral-8x7B-Instruct-v0.1"
        },
        TaskType.CONVERSATION: {
            "max_bootstrapped_demos": 6,
            "max_labeled_demos": 15,
            "max_rounds": 3,
            "teacher_model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        },
    }

    # Module progression levels
    MODULE_LEVELS = {
        "basic": "dspy.Predict",
        "better": "dspy.ChainOfThought",
        "best": "dspy.ReAct",
        "typed": "dspy.TypedPredictor"
    }

    # Retry configuration
    RETRY_CONFIG = {
        "max_retries": 3,
        "initial_delay": 1.0,
        "max_delay": 10.0,
        "exponential_base": 2,
        "jitter": True
    }


class ValidationConfig:
    """
    Validation configuration for output quality checks.
    """

    # Validation levels with thresholds
    VALIDATION_LEVELS = {
        "strict": {
            "min_confidence": 0.85,
            "min_reasoning_length": 100,
            "max_error_rate": 0.05,
            "require_all_fields": True
        },
        "moderate": {
            "min_confidence": 0.70,
            "min_reasoning_length": 50,
            "max_error_rate": 0.10,
            "require_all_fields": True
        },
        "lenient": {
            "min_confidence": 0.50,
            "min_reasoning_length": 20,
            "max_error_rate": 0.20,
            "require_all_fields": False
        }
    }

    # Task-specific validation rules
    TASK_VALIDATION = {
        TaskType.SENTIMENT: {
            "required_fields": ["sentiment", "confidence", "reasoning"],
            "valid_sentiments": ["positive", "negative", "neutral"],
            "confidence_range": (0.0, 1.0)
        },
        TaskType.QA_SIMPLE: {
            "required_fields": ["questions", "relevance_scores"],
            "min_questions": 1,
            "max_questions": 10,
            "relevance_range": (0.0, 1.0)
        },
        TaskType.QA_COMPLEX: {
            "required_fields": ["questions", "relevance_scores"],
            "min_questions": 1,
            "max_questions": 10,
            "relevance_range": (0.0, 1.0),
            "require_reasoning": True
        },
        TaskType.REASONING: {
            "required_fields": ["reasoning_steps", "solution", "confidence"],
            "min_steps": 2,
            "confidence_range": (0.0, 1.0)
        },
        TaskType.INSTRUCTION: {
            "required_fields": ["instruction", "output"],
            "optional_fields": ["input"],
            "min_instruction_length": 10,
            "min_output_length": 20
        },
        TaskType.CONVERSATION: {
            "required_fields": ["dialogue", "consistency_check"],
            "min_turns": 2,
            "max_turns": 20,
            "require_alternating_speakers": True
        },
    }


# Singleton instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    Get the singleton settings instance.
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """
    Reload settings from environment.
    Useful for testing or configuration changes.
    """
    global _settings
    _settings = Settings()
    return _settings


# Export commonly used configurations
settings = get_settings()
model_config = ModelConfig()
dspy_config = DSPyConfig()
validation_config = ValidationConfig()