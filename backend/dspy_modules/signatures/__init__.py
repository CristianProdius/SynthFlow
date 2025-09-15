"""
DSPy Signatures for SynthFlow synthetic data generation.

This module contains all signature definitions for various NLP tasks.
"""

from .sentiment import SentimentSignature, DetailedSentimentSignature
from .qa import (
    QASignature,
    AdvancedQASignature,
    ConversationalQASignature,
    QAPair,
    QAOutput,
)
from .reasoning import (
    ReasoningSignature,
    MathReasoningSignature,
    LogicalReasoningSignature,
    CausalReasoningSignature,
    DebugReasoningSignature,
    ReasoningStep,
    ReasoningOutput,
)
from .instruction import (
    InstructionSignature,
    BatchInstructionSignature,
    ChainedInstructionSignature,
    ConditionalInstructionSignature,
    SpecializedInstructionSignature,
    InstructionExample,
    InstructionDataset,
)
from .conversation import (
    ConversationSignature,
    StructuredConversationSignature,
    CustomerServiceConversation,
    DebateConversation,
    TutoringConversation,
    DialogueTurn,
    ConsistencyCheck,
    Conversation,
)

__all__ = [
    "SentimentSignature",
    "DetailedSentimentSignature",
    "QASignature",
    "AdvancedQASignature",
    "ConversationalQASignature",
    "QAPair",
    "QAOutput",
    "ReasoningSignature",
    "MathReasoningSignature",
    "LogicalReasoningSignature",
    "CausalReasoningSignature",
    "DebugReasoningSignature",
    "ReasoningStep",
    "ReasoningOutput",
    "InstructionSignature",
    "BatchInstructionSignature",
    "ChainedInstructionSignature",
    "ConditionalInstructionSignature",
    "SpecializedInstructionSignature",
    "InstructionExample",
    "InstructionDataset",
    "ConversationSignature",
    "StructuredConversationSignature",
    "CustomerServiceConversation",
    "DebateConversation",
    "TutoringConversation",
    "DialogueTurn",
    "ConsistencyCheck",
    "Conversation",
]