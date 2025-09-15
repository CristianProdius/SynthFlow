"""
Instruction-Following Signature for DSPy framework.

This module defines signatures for generating instruction-tuning datasets,
suitable for fine-tuning language models on task-specific instructions.
"""

from typing import Optional, List, Literal, Dict, Any
from pydantic import BaseModel, Field, field_validator
import dspy


class InstructionExample(BaseModel):
    """Single instruction-following example for training."""

    instruction: str = Field(
        description="Clear, specific instruction describing the task"
    )
    input: Optional[str] = Field(
        default=None,
        description="Optional input context or data for the instruction"
    )
    output: str = Field(
        description="Expected response or output for the given instruction"
    )
    task_type: str = Field(
        description="Category of the instruction task"
    )
    difficulty: Literal["easy", "medium", "hard"] = Field(
        default="medium",
        description="Difficulty level of the instruction"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the instruction"
    )

    @field_validator('instruction')
    @classmethod
    def validate_instruction(cls, v: str) -> str:
        """Ensure instruction is not empty and well-formed."""
        if not v or len(v.strip()) < 10:
            raise ValueError("Instruction must be at least 10 characters long")
        return v.strip()

    @field_validator('output')
    @classmethod
    def validate_output(cls, v: str) -> str:
        """Ensure output is not empty."""
        if not v or not v.strip():
            raise ValueError("Output cannot be empty")
        return v.strip()

    def to_alpaca_format(self) -> Dict[str, str]:
        """Convert to Alpaca dataset format."""
        return {
            "instruction": self.instruction,
            "input": self.input or "",
            "output": self.output
        }

    def to_sharegpt_format(self) -> Dict[str, List[Dict[str, str]]]:
        """Convert to ShareGPT conversation format."""
        user_message = self.instruction
        if self.input:
            user_message = f"{self.instruction}\n\nInput: {self.input}"

        return {
            "conversations": [
                {"from": "human", "value": user_message},
                {"from": "assistant", "value": self.output}
            ]
        }


class InstructionDataset(BaseModel):
    """Collection of instruction examples with metadata."""

    examples: List[InstructionExample] = Field(
        description="List of instruction-following examples"
    )
    dataset_name: str = Field(
        description="Name of the instruction dataset"
    )
    task_distribution: Dict[str, int] = Field(
        default_factory=dict,
        description="Distribution of task types in the dataset"
    )
    total_examples: int = Field(
        default=0,
        description="Total number of examples"
    )

    def model_post_init(self, __context) -> None:
        """Calculate dataset statistics after initialization."""
        self.total_examples = len(self.examples)
        self.task_distribution = {}
        for example in self.examples:
            task = example.task_type
            self.task_distribution[task] = self.task_distribution.get(task, 0) + 1


class InstructionSignature(dspy.Signature):
    """
    Generate training examples for instruction tuning.

    This signature creates instruction-following examples suitable for
    fine-tuning language models on specific task types.
    """

    # Input fields
    task_type: str = dspy.InputField(
        desc="Type of instruction to generate (e.g., 'summarization', 'translation', "
             "'code_generation', 'math_problem', 'creative_writing', 'classification', "
             "'extraction', 'question_answering', 'reasoning', 'editing')"
    )

    domain: Optional[str] = dspy.InputField(
        desc="Optional domain or subject area for the instruction (e.g., 'medical', "
             "'legal', 'technical', 'academic', 'business')",
        default=None
    )

    complexity_level: Optional[str] = dspy.InputField(
        desc="Optional complexity level: 'simple', 'intermediate', or 'advanced'",
        default="intermediate"
    )

    # Output fields
    instruction: str = dspy.OutputField(
        desc="Clear, specific instruction that describes the task to be performed. "
             "Should be actionable and unambiguous."
    )

    input: Optional[str] = dspy.OutputField(
        desc="Optional input context or data needed to complete the instruction. "
             "This could be text to process, data to analyze, or context for the task. "
             "Set to None or empty string if not needed."
    )

    output: str = dspy.OutputField(
        desc="Expected response or output that correctly completes the given instruction. "
             "Should be detailed and accurate."
    )


class BatchInstructionSignature(dspy.Signature):
    """
    Generate multiple instruction examples for a given task type.

    This signature creates diverse instruction examples for the same task category.
    """

    # Input fields
    task_type: str = dspy.InputField(
        desc="Type of instruction task to generate examples for"
    )

    num_examples: int = dspy.InputField(
        desc="Number of instruction examples to generate",
        default=5
    )

    diversity_focus: Optional[str] = dspy.InputField(
        desc="Aspect to vary across examples: 'domain', 'complexity', 'format', or 'length'",
        default="domain"
    )

    # Output fields as JSON strings for DSPy compatibility
    instruction_list: str = dspy.OutputField(
        desc="JSON array of instruction strings, each unique and task-appropriate"
    )

    inputs: str = dspy.OutputField(
        desc="JSON array of optional input contexts (null for instructions not needing input)"
    )

    outputs: str = dspy.OutputField(
        desc="JSON array of expected outputs corresponding to each instruction"
    )

    variations: str = dspy.OutputField(
        desc="Brief description of how diversity was achieved across the examples"
    )


class ChainedInstructionSignature(dspy.Signature):
    """
    Generate instruction sequences where outputs feed into next instructions.

    Useful for multi-step tasks and workflow training.
    """

    # Input fields
    task_sequence: str = dspy.InputField(
        desc="Comma-separated sequence of task types to chain together"
    )

    initial_context: str = dspy.InputField(
        desc="Starting context or data for the first instruction"
    )

    # Output fields
    instruction_chain: str = dspy.OutputField(
        desc="JSON array of chained instructions where each output becomes next input"
    )

    final_output: str = dspy.OutputField(
        desc="Final result after executing all instructions in sequence"
    )

    workflow_description: str = dspy.OutputField(
        desc="Description of the overall workflow and how steps connect"
    )


class ConditionalInstructionSignature(dspy.Signature):
    """
    Generate instructions with conditional logic and branching.

    Creates more complex instruction patterns for advanced model training.
    """

    # Input fields
    task_type: str = dspy.InputField(
        desc="Base task type for the instruction"
    )

    condition_type: str = dspy.InputField(
        desc="Type of condition: 'if_then', 'multiple_choice', 'validation', or 'error_handling'"
    )

    # Output fields
    instruction: str = dspy.OutputField(
        desc="Instruction with conditional logic or branching requirements"
    )

    input: Optional[str] = dspy.OutputField(
        desc="Input that may trigger different conditional paths"
    )

    primary_output: str = dspy.OutputField(
        desc="Expected output for the main/success case"
    )

    alternative_outputs: str = dspy.OutputField(
        desc="JSON object mapping conditions to alternative outputs"
    )


class SpecializedInstructionSignature(dspy.Signature):
    """
    Generate domain-specific instruction examples.

    Tailored for specific domains requiring specialized knowledge.
    """

    # Input fields
    task_type: str = dspy.InputField(
        desc="Specific task within the domain"
    )

    domain: str = dspy.InputField(
        desc="Specialized domain (e.g., 'medical_diagnosis', 'legal_analysis', "
             "'code_review', 'data_science', 'creative_writing')"
    )

    expertise_level: str = dspy.InputField(
        desc="Required expertise: 'beginner', 'intermediate', 'expert'",
        default="intermediate"
    )

    format_requirements: Optional[str] = dspy.InputField(
        desc="Optional specific format requirements for input/output",
        default=None
    )

    # Output fields
    instruction: str = dspy.OutputField(
        desc="Domain-specific instruction with appropriate terminology and complexity"
    )

    input: Optional[str] = dspy.OutputField(
        desc="Domain-relevant input data or context"
    )

    output: str = dspy.OutputField(
        desc="Expert-level response appropriate for the domain and expertise level"
    )

    domain_concepts: str = dspy.OutputField(
        desc="Key domain concepts or knowledge demonstrated in this example"
    )