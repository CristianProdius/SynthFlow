"""
DSPy signatures for evaluation tasks.

This module defines signatures for evaluating text quality,
comparing responses, and generating assessment metrics.
"""

from typing import List, Optional
import dspy


class EvaluationSignature(dspy.Signature):
    """
    Evaluate text quality based on multiple criteria.

    This signature assesses text across various dimensions like
    clarity, accuracy, completeness, and relevance.
    """

    # Input fields
    text: str = dspy.InputField(
        desc="Text to evaluate for quality and effectiveness"
    )

    evaluation_type: Optional[str] = dspy.InputField(
        desc="Type of evaluation: quality, accuracy, completeness, or general",
        default="quality"
    )

    criteria: Optional[str] = dspy.InputField(
        desc="Specific evaluation criteria to focus on (comma-separated)",
        default=None
    )

    # Output fields
    overall_score: float = dspy.OutputField(
        desc="Overall evaluation score from 0.0 (worst) to 1.0 (best)"
    )

    strengths: List[str] = dspy.OutputField(
        desc="List of 2-3 main strengths identified in the text"
    )

    weaknesses: List[str] = dspy.OutputField(
        desc="List of 2-3 main weaknesses or areas for improvement"
    )

    suggestions: List[str] = dspy.OutputField(
        desc="List of 2-3 actionable suggestions for improvement"
    )

    confidence: float = dspy.OutputField(
        desc="Confidence in the evaluation from 0.0 to 1.0"
    )

    detailed_scores: str = dspy.OutputField(
        desc="JSON string with detailed scores for each criterion"
    )


class ComparisonSignature(dspy.Signature):
    """
    Compare two responses and determine which is better.

    This signature evaluates two texts comparatively across
    multiple dimensions and identifies the superior response.
    """

    # Input fields
    response_a: str = dspy.InputField(
        desc="First response to compare"
    )

    response_b: str = dspy.InputField(
        desc="Second response to compare"
    )

    comparison_criteria: Optional[str] = dspy.InputField(
        desc="Criteria for comparison (comma-separated)",
        default="quality,accuracy,relevance"
    )

    # Output fields
    winner: str = dspy.OutputField(
        desc="Which response is better: 'A', 'B', or 'tie'"
    )

    margin: float = dspy.OutputField(
        desc="Winning margin from 0.0 (tie) to 1.0 (clear winner)"
    )

    a_strengths: List[str] = dspy.OutputField(
        desc="Strengths of response A"
    )

    b_strengths: List[str] = dspy.OutputField(
        desc="Strengths of response B"
    )

    key_differences: List[str] = dspy.OutputField(
        desc="Key differences between the responses"
    )

    improvement_suggestions: str = dspy.OutputField(
        desc="Suggestions to improve the weaker response"
    )


class MetaEvaluationSignature(dspy.Signature):
    """
    Evaluate the quality of an evaluation itself.

    This meta-evaluation signature assesses whether an evaluation
    is fair, thorough, and well-justified.
    """

    # Input fields
    original_text: str = dspy.InputField(
        desc="The original text that was evaluated"
    )

    evaluation: str = dspy.InputField(
        desc="The evaluation to assess"
    )

    # Output fields
    evaluation_quality: float = dspy.OutputField(
        desc="Quality score of the evaluation from 0.0 to 1.0"
    )

    thoroughness: float = dspy.OutputField(
        desc="How thorough is the evaluation (0.0 to 1.0)"
    )

    fairness: float = dspy.OutputField(
        desc="How fair and unbiased is the evaluation (0.0 to 1.0)"
    )

    justification_quality: float = dspy.OutputField(
        desc="Quality of reasoning and justification (0.0 to 1.0)"
    )

    missing_aspects: List[str] = dspy.OutputField(
        desc="Important aspects missing from the evaluation"
    )

    evaluation_improvements: List[str] = dspy.OutputField(
        desc="Ways to improve the evaluation"
    )