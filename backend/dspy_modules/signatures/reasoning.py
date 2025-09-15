"""
Multi-step Reasoning Signature for DSPy framework.

This module defines signatures for problems requiring step-by-step reasoning,
logical deduction, and structured problem-solving approaches.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator
import dspy


class ReasoningStep(BaseModel):
    """Individual step in the reasoning process."""

    step_number: int = Field(
        ge=1,
        description="Sequential step number starting from 1"
    )
    description: str = Field(
        description="Clear description of what this step accomplishes"
    )
    reasoning: str = Field(
        description="Detailed explanation of the logic or calculation in this step"
    )
    result: Optional[str] = Field(
        default=None,
        description="Intermediate result or conclusion from this step"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in this specific step (0.0 to 1.0)"
    )

    @field_validator('confidence')
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        """Ensure confidence is within valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {v}")
        return round(v, 2)


class ReasoningOutput(BaseModel):
    """Structured output for reasoning tasks."""

    reasoning_steps: List[ReasoningStep] = Field(
        description="Ordered list of reasoning steps from problem to solution"
    )
    solution: str = Field(
        description="Final answer or solution to the problem"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall confidence in the final solution (0.0 to 1.0)"
    )
    approach: str = Field(
        description="Type of reasoning approach used (e.g., deductive, inductive, analytical)"
    )
    assumptions: List[str] = Field(
        default_factory=list,
        description="Key assumptions made during reasoning"
    )

    @field_validator('reasoning_steps')
    @classmethod
    def validate_steps(cls, v: List[ReasoningStep]) -> List[ReasoningStep]:
        """Ensure we have at least one reasoning step."""
        if not v:
            raise ValueError("At least one reasoning step is required")
        # Ensure steps are properly numbered
        for i, step in enumerate(v, 1):
            if step.step_number != i:
                step.step_number = i
        return v

    @field_validator('confidence')
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        """Ensure confidence is within valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {v}")
        return round(v, 2)


class ReasoningSignature(dspy.Signature):
    """
    Solve problems with explicit reasoning chain.

    This signature breaks down complex problems into step-by-step
    reasoning, providing transparency in the problem-solving process.
    """

    # Input fields
    problem: str = dspy.InputField(
        desc="Problem statement or question requiring step-by-step reasoning to solve"
    )

    problem_type: Optional[str] = dspy.InputField(
        desc="Optional problem type hint: mathematical, logical, analytical, scientific, or general",
        default=None
    )

    constraints: Optional[str] = dspy.InputField(
        desc="Optional constraints or requirements for the solution",
        default=None
    )

    # Output fields - using list of strings as requested
    reasoning_steps: List[str] = dspy.OutputField(
        desc="List of reasoning steps, each string describing one logical step from problem to solution"
    )

    solution: str = dspy.OutputField(
        desc="Final answer or solution to the problem, clearly stated"
    )

    confidence: float = dspy.OutputField(
        desc="Solution confidence score from 0.0 (no confidence) to 1.0 (complete confidence)"
    )


class MathReasoningSignature(dspy.Signature):
    """
    Specialized signature for mathematical problem-solving.

    Includes step-by-step calculations with intermediate results.
    """

    # Input fields
    problem: str = dspy.InputField(
        desc="Mathematical problem statement"
    )

    show_work: bool = dspy.InputField(
        desc="Whether to show detailed calculations in each step",
        default=True
    )

    # Output fields
    reasoning_steps: List[str] = dspy.OutputField(
        desc="List of calculation steps with formulas and intermediate results"
    )

    solution: str = dspy.OutputField(
        desc="Final numerical answer or mathematical expression"
    )

    confidence: float = dspy.OutputField(
        desc="Confidence in the mathematical solution (0.0 to 1.0)"
    )

    verification: str = dspy.OutputField(
        desc="Verification of the answer by substitution or alternative method"
    )


class LogicalReasoningSignature(dspy.Signature):
    """
    Signature for logical deduction and inference problems.

    Handles syllogisms, logical puzzles, and deductive reasoning.
    """

    # Input fields
    problem: str = dspy.InputField(
        desc="Logical problem or puzzle requiring deductive reasoning"
    )

    premises: Optional[str] = dspy.InputField(
        desc="Optional explicit premises or given facts, comma-separated",
        default=None
    )

    # Output fields
    reasoning_steps: List[str] = dspy.OutputField(
        desc="List of logical deduction steps, each building on previous conclusions"
    )

    solution: str = dspy.OutputField(
        desc="Logical conclusion or answer to the problem"
    )

    confidence: float = dspy.OutputField(
        desc="Confidence in the logical conclusion (0.0 to 1.0)"
    )

    validity_check: str = dspy.OutputField(
        desc="Analysis of the logical validity and any potential fallacies"
    )


class CausalReasoningSignature(dspy.Signature):
    """
    Signature for cause-and-effect analysis and causal reasoning.

    Useful for analyzing relationships, predicting outcomes, and understanding systems.
    """

    # Input fields
    problem: str = dspy.InputField(
        desc="Situation or system requiring causal analysis"
    )

    context: Optional[str] = dspy.InputField(
        desc="Optional additional context about the domain or system",
        default=None
    )

    # Output fields
    reasoning_steps: List[str] = dspy.OutputField(
        desc="List of causal reasoning steps identifying relationships and effects"
    )

    solution: str = dspy.OutputField(
        desc="Final analysis or prediction based on causal relationships"
    )

    confidence: float = dspy.OutputField(
        desc="Confidence in the causal analysis (0.0 to 1.0)"
    )

    causal_chain: str = dspy.OutputField(
        desc="Summary of the causal chain: A → B → C format"
    )


class DebugReasoningSignature(dspy.Signature):
    """
    Signature for debugging and troubleshooting reasoning.

    Systematic approach to identifying and solving problems in code or systems.
    """

    # Input fields
    problem: str = dspy.InputField(
        desc="Bug description or system malfunction to debug"
    )

    error_message: Optional[str] = dspy.InputField(
        desc="Optional error message or stack trace",
        default=None
    )

    system_info: Optional[str] = dspy.InputField(
        desc="Optional system or environment information",
        default=None
    )

    # Output fields
    reasoning_steps: List[str] = dspy.OutputField(
        desc="List of debugging steps: hypothesis → test → result"
    )

    solution: str = dspy.OutputField(
        desc="Root cause and recommended fix"
    )

    confidence: float = dspy.OutputField(
        desc="Confidence in the diagnosis (0.0 to 1.0)"
    )

    prevention: str = dspy.OutputField(
        desc="Suggestions to prevent similar issues in the future"
    )