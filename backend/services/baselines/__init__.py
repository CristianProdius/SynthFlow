"""
Baseline implementations for comparison with DSPy optimized versions.

These implementations use manual prompt engineering and direct API calls
to establish a performance baseline for each task type.
"""

from .sentiment_baseline import (
    BaselineSentimentAnalyzer,
    SentimentResult,
    BaselineComparison,
)
from .qa_baseline import (
    BaselineQAGenerator,
    QAPair,
    QAGenerationResult,
)
from .reasoning_baseline import (
    BaselineReasoningEngine,
    ReasoningStep,
    ReasoningResult,
)
from .instruction_baseline import (
    BaselineInstructionGenerator,
    InstructionExample,
    InstructionGenerationResult,
)
from .conversation_baseline import (
    BaselineConversationGenerator,
    DialogueTurn,
    ConsistencyCheck,
    ConversationResult,
)

__all__ = [
    "BaselineSentimentAnalyzer",
    "SentimentResult",
    "BaselineComparison",
    "BaselineQAGenerator",
    "QAPair",
    "QAGenerationResult",
    "BaselineReasoningEngine",
    "ReasoningStep",
    "ReasoningResult",
    "BaselineInstructionGenerator",
    "InstructionExample",
    "InstructionGenerationResult",
    "BaselineConversationGenerator",
    "DialogueTurn",
    "ConsistencyCheck",
    "ConversationResult",
]