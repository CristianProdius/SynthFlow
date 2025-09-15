"""
DSPy Programs for synthetic data generation.

This module contains DSPy programs that use signatures with various
optimization techniques like Predict, ChainOfThought, and BootstrapFewShot.
"""

from .sentiment_program import (
    SentimentProgram,
    ConfiguredSentimentProgram,
    SentimentOutput,
)
from .qa_program import (
    QAProgram,
    ConfiguredQAProgram,
    QAGenerationOutput,
)
from .reasoning_program import (
    ReasoningProgram,
    ConfiguredReasoningProgram,
    ReasoningProgramOutput,
)
from .instruction_program import (
    InstructionProgram,
    ConfiguredInstructionProgram,
    InstructionProgramOutput,
    TASK_TYPES,
)
from .conversation_program import (
    ConversationProgram,
    ConfiguredConversationProgram,
    ConversationProgramOutput,
    ConsistencyMetrics,
)
from .evaluation_program import (
    EvaluationProgram,
    BasicEvaluationProgram,
    ChainOfThoughtEvaluationProgram,
    OptimizedEvaluationProgram,
    EvaluationOutput,
)

__all__ = [
    "SentimentProgram",
    "ConfiguredSentimentProgram",
    "SentimentOutput",
    "QAProgram",
    "ConfiguredQAProgram",
    "QAGenerationOutput",
    "ReasoningProgram",
    "ConfiguredReasoningProgram",
    "ReasoningProgramOutput",
    "InstructionProgram",
    "ConfiguredInstructionProgram",
    "InstructionProgramOutput",
    "TASK_TYPES",
    "ConversationProgram",
    "ConfiguredConversationProgram",
    "ConversationProgramOutput",
    "ConsistencyMetrics",
    "EvaluationProgram",
    "BasicEvaluationProgram",
    "ChainOfThoughtEvaluationProgram",
    "OptimizedEvaluationProgram",
    "EvaluationOutput",
]