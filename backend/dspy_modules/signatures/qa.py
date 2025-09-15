"""
Question-Answer Generation Signature for DSPy framework.

This module defines signatures for generating Q&A pairs from context,
with relevance scoring and structured JSON output.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
import dspy


class QAPair(BaseModel):
    """Single question-answer pair with metadata."""

    question: str = Field(
        description="A clear, specific question derived from the context"
    )
    answer: str = Field(
        description="Complete and accurate answer based on the context"
    )
    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance score from 0.0 to 1.0 indicating how well the Q&A captures key information"
    )
    difficulty: str = Field(
        default="medium",
        description="Question difficulty: easy, medium, or hard"
    )
    question_type: str = Field(
        description="Type of question: factual, inferential, conceptual, or analytical"
    )

    @field_validator('relevance_score')
    @classmethod
    def validate_relevance_score(cls, v: float) -> float:
        """Ensure relevance score is within valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Relevance score must be between 0.0 and 1.0, got {v}")
        return round(v, 2)

    @field_validator('difficulty')
    @classmethod
    def validate_difficulty(cls, v: str) -> str:
        """Ensure difficulty is valid."""
        valid_difficulties = {"easy", "medium", "hard"}
        if v.lower() not in valid_difficulties:
            raise ValueError(f"Difficulty must be one of {valid_difficulties}, got {v}")
        return v.lower()

    @field_validator('question_type')
    @classmethod
    def validate_question_type(cls, v: str) -> str:
        """Ensure question type is valid."""
        valid_types = {"factual", "inferential", "conceptual", "analytical"}
        if v.lower() not in valid_types:
            raise ValueError(f"Question type must be one of {valid_types}, got {v}")
        return v.lower()


class QAOutput(BaseModel):
    """Structured output for Q&A generation."""

    qa_pairs: List[QAPair] = Field(
        description="List of generated question-answer pairs"
    )
    total_pairs: int = Field(
        description="Total number of Q&A pairs generated"
    )
    average_relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="Average relevance score across all pairs"
    )
    context_coverage: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated percentage of context covered by Q&A pairs"
    )

    @field_validator('qa_pairs')
    @classmethod
    def validate_qa_pairs(cls, v: List[QAPair]) -> List[QAPair]:
        """Ensure we have at least one Q&A pair."""
        if not v:
            raise ValueError("At least one Q&A pair must be generated")
        return v

    def model_post_init(self, __context) -> None:
        """Calculate derived fields after initialization."""
        if self.qa_pairs:
            self.total_pairs = len(self.qa_pairs)
            self.average_relevance = round(
                sum(pair.relevance_score for pair in self.qa_pairs) / len(self.qa_pairs),
                2
            )


class QASignature(dspy.Signature):
    """
    Generate diverse Q&A pairs from context.

    This signature analyzes the provided context and generates
    multiple question-answer pairs with relevance scoring and
    structured JSON output.
    """

    # Input fields
    context: str = dspy.InputField(
        desc="Source text from which to generate Q&A pairs. Can be a paragraph, article, or document."
    )

    num_pairs: int = dspy.InputField(
        desc="Target number of Q&A pairs to generate (typically 3-10)",
        default=5
    )

    focus_areas: Optional[str] = dspy.InputField(
        desc="Optional comma-separated list of topics or themes to focus on",
        default=None
    )

    # Output fields - using JSON string for DSPy compatibility
    questions: str = dspy.OutputField(
        desc="JSON string containing list of question-answer pairs with metadata. "
             "Each pair should include: question, answer, relevance_score (0-1), "
             "difficulty (easy/medium/hard), and question_type (factual/inferential/conceptual/analytical)"
    )

    relevance_scores: str = dspy.OutputField(
        desc="JSON array of relevance scores (0-1) for each Q&A pair, "
             "indicating how well each captures key information from the context"
    )

    coverage_analysis: str = dspy.OutputField(
        desc="Brief analysis of how well the Q&A pairs cover the main topics and "
             "key information in the context, including any gaps"
    )


class AdvancedQASignature(dspy.Signature):
    """
    Advanced Q&A generation with multi-hop reasoning and context synthesis.

    This signature generates more complex Q&A pairs that may require
    combining information from multiple parts of the context.
    """

    # Input fields
    context: str = dspy.InputField(
        desc="Source text for Q&A generation, potentially containing multiple related topics"
    )

    num_pairs: int = dspy.InputField(
        desc="Number of Q&A pairs to generate",
        default=5
    )

    complexity_level: str = dspy.InputField(
        desc="Desired complexity: simple (direct extraction), moderate (some inference), "
             "complex (multi-hop reasoning)",
        default="moderate"
    )

    question_formats: Optional[str] = dspy.InputField(
        desc="Optional comma-separated list of question formats to include "
             "(e.g., 'what', 'why', 'how', 'compare', 'evaluate')",
        default=None
    )

    # Output fields
    qa_data: str = dspy.OutputField(
        desc="JSON string with Q&A pairs including question, answer, relevance_score, "
             "difficulty, question_type, and reasoning_steps (for complex questions)"
    )

    relevance_matrix: str = dspy.OutputField(
        desc="JSON matrix showing relevance scores and interconnections between Q&A pairs"
    )

    synthesis_notes: str = dspy.OutputField(
        desc="Notes on how information was synthesized across the context to create complex questions"
    )


class ConversationalQASignature(dspy.Signature):
    """
    Generate Q&A pairs formatted as natural conversation.

    This signature creates Q&A pairs that flow like a natural dialogue,
    useful for chatbot training or conversational AI datasets.
    """

    # Input fields
    context: str = dspy.InputField(
        desc="Source material for generating conversational Q&A"
    )

    conversation_style: str = dspy.InputField(
        desc="Style of conversation: formal, casual, educational, or technical",
        default="educational"
    )

    num_exchanges: int = dspy.InputField(
        desc="Number of Q&A exchanges to generate",
        default=5
    )

    # Output fields
    dialogue: str = dspy.OutputField(
        desc="JSON array of conversational Q&A exchanges with natural flow and context awareness"
    )

    coherence_scores: str = dspy.OutputField(
        desc="JSON array of scores (0-1) indicating conversational coherence for each exchange"
    )

    topic_progression: str = dspy.OutputField(
        desc="Description of how topics naturally progress through the conversation"
    )