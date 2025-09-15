"""
Conversation Generation Signature for DSPy framework.

This module defines signatures for generating multi-turn dialogues,
conversations, and interactive exchanges with consistency validation.
"""

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
import dspy


class DialogueTurn(BaseModel):
    """Single turn in a conversation."""

    speaker: str = Field(
        description="Speaker identifier (e.g., 'User', 'Assistant', 'Alice', 'Bob')"
    )
    message: str = Field(
        description="The content of what the speaker says"
    )
    turn_number: int = Field(
        ge=1,
        description="Sequential turn number in the conversation"
    )
    intent: Optional[str] = Field(
        default=None,
        description="Intent or purpose of this turn (e.g., 'question', 'answer', 'clarification')"
    )
    emotion: Optional[str] = Field(
        default=None,
        description="Emotional tone of the message (e.g., 'neutral', 'curious', 'frustrated')"
    )
    references_turn: Optional[int] = Field(
        default=None,
        description="Turn number this message references or responds to"
    )

    @field_validator('message')
    @classmethod
    def validate_message(cls, v: str) -> str:
        """Ensure message is not empty."""
        if not v or not v.strip():
            raise ValueError("Message cannot be empty")
        return v.strip()

    @field_validator('speaker')
    @classmethod
    def validate_speaker(cls, v: str) -> str:
        """Ensure speaker is identified."""
        if not v or not v.strip():
            raise ValueError("Speaker must be identified")
        return v.strip()


class ConsistencyCheck(BaseModel):
    """Validation results for conversation consistency."""

    is_consistent: bool = Field(
        description="Whether the conversation maintains logical consistency"
    )
    coherence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall coherence score from 0.0 to 1.0"
    )
    issues_found: List[str] = Field(
        default_factory=list,
        description="List of consistency issues detected"
    )
    topic_drift: float = Field(
        ge=0.0,
        le=1.0,
        description="Measure of how much the conversation drifts from original topic"
    )
    speaker_consistency: Dict[str, bool] = Field(
        default_factory=dict,
        description="Whether each speaker maintains consistent personality/knowledge"
    )

    @field_validator('coherence_score')
    @classmethod
    def validate_coherence(cls, v: float) -> float:
        """Ensure coherence score is within range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Coherence score must be between 0.0 and 1.0, got {v}")
        return round(v, 2)


class Conversation(BaseModel):
    """Complete conversation with metadata."""

    dialogue: List[DialogueTurn] = Field(
        description="Ordered list of dialogue turns"
    )
    topic: str = Field(
        description="Main topic or context of the conversation"
    )
    participants: List[str] = Field(
        description="List of unique participants in the conversation"
    )
    total_turns: int = Field(
        description="Total number of turns in the conversation"
    )
    conversation_type: str = Field(
        description="Type of conversation (e.g., 'casual', 'technical', 'customer_support')"
    )
    consistency_check: ConsistencyCheck = Field(
        description="Validation results for conversation consistency"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the conversation"
    )

    def model_post_init(self, __context) -> None:
        """Calculate derived fields after initialization."""
        if self.dialogue:
            self.total_turns = len(self.dialogue)
            self.participants = list(set(turn.speaker for turn in self.dialogue))
            # Ensure turns are properly numbered
            for i, turn in enumerate(self.dialogue, 1):
                turn.turn_number = i

    @field_validator('dialogue')
    @classmethod
    def validate_dialogue(cls, v: List[DialogueTurn]) -> List[DialogueTurn]:
        """Ensure dialogue has at least two turns."""
        if len(v) < 2:
            raise ValueError("Conversation must have at least 2 turns")
        return v


class ConversationSignature(dspy.Signature):
    """
    Generate coherent multi-turn conversations.

    This signature creates natural dialogues between participants
    with consistency checking and logical flow validation.
    """

    # Input fields
    context: str = dspy.InputField(
        desc="Conversation topic, scenario, or initial context to discuss"
    )

    num_turns: int = dspy.InputField(
        desc="Target number of conversation turns (typically 4-12)",
        default=6
    )

    speakers: Optional[str] = dspy.InputField(
        desc="Optional comma-separated list of speaker names (e.g., 'Alice,Bob' or 'User,Assistant')",
        default=None
    )

    conversation_style: Optional[str] = dspy.InputField(
        desc="Optional style: 'casual', 'formal', 'technical', 'educational', 'debate'",
        default="casual"
    )

    # Output fields - using List for dialogue turns as requested
    dialogue: List[str] = dspy.OutputField(
        desc="List of speaker turns, each formatted as 'Speaker: Message'"
    )

    consistency_check: str = dspy.OutputField(
        desc="Logical flow validation describing consistency, coherence, "
             "topic adherence, and any issues found"
    )


class StructuredConversationSignature(dspy.Signature):
    """
    Generate conversations with detailed structure and metadata.

    Provides more control over conversation generation with rich metadata.
    """

    # Input fields
    context: str = dspy.InputField(
        desc="Detailed context or scenario for the conversation"
    )

    participants_info: str = dspy.InputField(
        desc="JSON string describing each participant's role, knowledge, and personality"
    )

    conversation_goal: str = dspy.InputField(
        desc="The objective or purpose of this conversation"
    )

    num_turns: int = dspy.InputField(
        desc="Number of turns to generate",
        default=8
    )

    # Output fields
    dialogue_json: str = dspy.OutputField(
        desc="JSON array of dialogue turns with speaker, message, intent, and emotion"
    )

    topic_progression: str = dspy.OutputField(
        desc="Description of how topics evolve throughout the conversation"
    )

    consistency_analysis: str = dspy.OutputField(
        desc="Detailed analysis of consistency including coherence score, "
             "speaker consistency, and topic drift"
    )

    goal_achievement: str = dspy.OutputField(
        desc="Assessment of whether the conversation achieved its stated goal"
    )


class CustomerServiceConversation(dspy.Signature):
    """
    Generate customer service dialogues.

    Specialized for training customer support models.
    """

    # Input fields
    issue_description: str = dspy.InputField(
        desc="Customer's problem or inquiry"
    )

    company_context: Optional[str] = dspy.InputField(
        desc="Optional company policies or product information",
        default=None
    )

    resolution_type: str = dspy.InputField(
        desc="How to resolve: 'solved', 'escalated', 'information_provided', 'unresolved'",
        default="solved"
    )

    # Output fields
    dialogue: List[str] = dspy.OutputField(
        desc="Customer service conversation with alternating customer and agent turns"
    )

    satisfaction_indicators: str = dspy.OutputField(
        desc="Analysis of customer satisfaction signals throughout the conversation"
    )

    consistency_check: str = dspy.OutputField(
        desc="Validation of agent responses for policy compliance and consistency"
    )


class DebateConversation(dspy.Signature):
    """
    Generate debate or argumentative dialogues.

    Creates balanced discussions with opposing viewpoints.
    """

    # Input fields
    topic: str = dspy.InputField(
        desc="Debate topic or controversial statement"
    )

    stance_a: str = dspy.InputField(
        desc="Position or argument for side A"
    )

    stance_b: str = dspy.InputField(
        desc="Position or argument for side B"
    )

    num_rounds: int = dspy.InputField(
        desc="Number of debate rounds",
        default=3
    )

    # Output fields
    dialogue: List[str] = dspy.OutputField(
        desc="Debate turns with claims, evidence, and rebuttals"
    )

    argument_strength: str = dspy.OutputField(
        desc="Analysis of argument quality and persuasiveness for each side"
    )

    consistency_check: str = dspy.OutputField(
        desc="Validation of logical consistency and absence of contradictions"
    )


class TutoringConversation(dspy.Signature):
    """
    Generate educational tutoring dialogues.

    Creates conversations for teaching and learning scenarios.
    """

    # Input fields
    subject: str = dspy.InputField(
        desc="Subject or topic being taught"
    )

    student_level: str = dspy.InputField(
        desc="Student's knowledge level: 'beginner', 'intermediate', 'advanced'"
    )

    learning_objective: str = dspy.InputField(
        desc="What the student should learn from this conversation"
    )

    teaching_style: Optional[str] = dspy.InputField(
        desc="Optional teaching approach: 'socratic', 'direct', 'exploratory'",
        default="socratic"
    )

    # Output fields
    dialogue: List[str] = dspy.OutputField(
        desc="Educational dialogue with tutor guidance and student responses"
    )

    learning_progression: str = dspy.OutputField(
        desc="Analysis of how student understanding develops through the conversation"
    )

    consistency_check: str = dspy.OutputField(
        desc="Validation of pedagogical consistency and accuracy of information"
    )