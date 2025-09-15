"""
DSPy program for evaluation tasks.

This module implements evaluation capabilities using DSPy's
programmable approach for assessing text quality and comparisons.
"""

import json
import logging
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

import dspy
from dspy import Predict, ChainOfThought, Module

# Import our signature
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from backend.dspy_modules.signatures.evaluation import (
    EvaluationSignature,
    ComparisonSignature,
    MetaEvaluationSignature
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationOutput:
    """Structured output for evaluation results."""
    overall_score: float
    strengths: List[str]
    weaknesses: List[str]
    suggestions: List[str]
    confidence: float
    detailed_scores: Dict[str, float]
    evaluation_type: str
    latency_ms: float
    raw_output: Any


class EvaluationProgram(Module):
    """
    DSPy program for text evaluation.

    This program can evaluate text quality, compare responses,
    and perform meta-evaluations using either Predict or ChainOfThought.
    """

    def __init__(
        self,
        use_chain_of_thought: bool = False,
        strict_scoring: bool = True
    ):
        """
        Initialize the evaluation program.

        Args:
            use_chain_of_thought: Whether to use ChainOfThought for reasoning
            strict_scoring: Whether to enforce strict score validation
        """
        super().__init__()

        # Select predictor type
        if use_chain_of_thought:
            self.evaluator = ChainOfThought(EvaluationSignature)
            self.comparator = ChainOfThought(ComparisonSignature)
            self.meta_evaluator = ChainOfThought(MetaEvaluationSignature)
        else:
            self.evaluator = Predict(EvaluationSignature)
            self.comparator = Predict(ComparisonSignature)
            self.meta_evaluator = Predict(MetaEvaluationSignature)

        self.use_cot = use_chain_of_thought
        self.strict_scoring = strict_scoring
        self.last_usage = None

    def forward(
        self,
        text: str,
        evaluation_type: Optional[str] = None,
        criteria: Optional[str] = None
    ) -> dspy.Prediction:
        """
        Forward pass through the evaluation predictor.

        Args:
            text: Text to evaluate
            evaluation_type: Type of evaluation
            criteria: Specific criteria to focus on

        Returns:
            dspy.Prediction with evaluation results
        """
        # Build inputs - always include all fields to avoid DSPy warnings
        inputs = {
            "text": text,
            "evaluation_type": evaluation_type,
            "criteria": criteria
        }

        # Call predictor
        prediction = self.evaluator(**inputs)

        # Store usage if available
        if hasattr(prediction, '_usage'):
            self.last_usage = prediction._usage

        return prediction

    def _parse_detailed_scores(self, scores_json: str) -> Dict[str, float]:
        """
        Parse detailed scores from JSON string.

        Args:
            scores_json: JSON string with scores

        Returns:
            Dictionary of criterion -> score
        """
        try:
            if isinstance(scores_json, dict):
                return scores_json

            scores = json.loads(scores_json)
            if isinstance(scores, dict):
                # Ensure all values are floats
                return {k: float(v) for k, v in scores.items()}
            else:
                logger.warning(f"Unexpected scores format: {type(scores)}")
                return {}
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse detailed scores: {e}")
            return {}

    def _validate_score(self, score: Any, default: float = 0.5) -> float:
        """
        Validate and normalize a score to [0, 1] range.

        Args:
            score: Score to validate
            default: Default value if invalid

        Returns:
            Valid score between 0 and 1
        """
        try:
            score_float = float(score)
            # Clamp to [0, 1]
            return max(0.0, min(1.0, score_float))
        except (TypeError, ValueError):
            logger.warning(f"Invalid score value: {score}, using default {default}")
            return default

    def run(
        self,
        text: str,
        evaluation_type: str = "quality",
        criteria: Optional[str] = None,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Run evaluation and return structured output.

        Args:
            text: Text to evaluate
            evaluation_type: Type of evaluation
            criteria: Specific criteria
            return_structured: Whether to return structured output

        Returns:
            Structured evaluation results
        """
        start_time = time.time()

        try:
            # Run prediction - always pass all fields to avoid DSPy warnings
            prediction = self.evaluator(
                text=text,
                evaluation_type=evaluation_type,
                criteria=criteria
            )

            # Extract outputs
            overall_score = self._validate_score(
                getattr(prediction, 'overall_score', 0.5)
            )
            confidence = self._validate_score(
                getattr(prediction, 'confidence', 0.5)
            )

            # Extract lists
            strengths = getattr(prediction, 'strengths', [])
            if isinstance(strengths, str):
                strengths = [s.strip() for s in strengths.split(',')]

            weaknesses = getattr(prediction, 'weaknesses', [])
            if isinstance(weaknesses, str):
                weaknesses = [w.strip() for w in weaknesses.split(',')]

            suggestions = getattr(prediction, 'suggestions', [])
            if isinstance(suggestions, str):
                suggestions = [s.strip() for s in suggestions.split(',')]

            # Parse detailed scores
            detailed_scores_raw = getattr(prediction, 'detailed_scores', '{}')
            detailed_scores = self._parse_detailed_scores(detailed_scores_raw)

            latency_ms = (time.time() - start_time) * 1000

            if return_structured:
                return EvaluationOutput(
                    overall_score=overall_score,
                    strengths=strengths[:3],  # Limit to 3
                    weaknesses=weaknesses[:3],
                    suggestions=suggestions[:3],
                    confidence=confidence,
                    detailed_scores=detailed_scores,
                    evaluation_type=evaluation_type,
                    latency_ms=latency_ms,
                    raw_output=prediction
                ).__dict__
            else:
                return {
                    "overall_score": overall_score,
                    "strengths": strengths,
                    "weaknesses": weaknesses,
                    "suggestions": suggestions,
                    "confidence": confidence,
                    "detailed_scores": detailed_scores,
                    "latency_ms": latency_ms
                }

        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            latency_ms = (time.time() - start_time) * 1000

            # Return default result on error
            default_output = EvaluationOutput(
                overall_score=0.0,
                strengths=[],
                weaknesses=[f"Evaluation error: {str(e)}"],
                suggestions=[],
                confidence=0.0,
                detailed_scores={},
                evaluation_type=evaluation_type,
                latency_ms=latency_ms,
                raw_output=None
            )

            return default_output.__dict__ if return_structured else {
                "overall_score": 0.0,
                "strengths": [],
                "weaknesses": [f"Error: {str(e)}"],
                "suggestions": [],
                "confidence": 0.0,
                "detailed_scores": {},
                "latency_ms": latency_ms
            }

    def compare(
        self,
        response_a: str,
        response_b: str,
        comparison_criteria: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Compare two responses.

        Args:
            response_a: First response
            response_b: Second response
            comparison_criteria: Criteria for comparison

        Returns:
            Comparison results
        """
        start_time = time.time()

        try:
            # Run comparison - always pass all fields
            prediction = self.comparator(
                response_a=response_a,
                response_b=response_b,
                comparison_criteria=comparison_criteria
            )

            # Extract results
            winner = getattr(prediction, 'winner', 'tie')
            margin = self._validate_score(getattr(prediction, 'margin', 0.5))

            # Extract lists
            a_strengths = getattr(prediction, 'a_strengths', [])
            if isinstance(a_strengths, str):
                a_strengths = [s.strip() for s in a_strengths.split(',')]

            b_strengths = getattr(prediction, 'b_strengths', [])
            if isinstance(b_strengths, str):
                b_strengths = [s.strip() for s in b_strengths.split(',')]

            key_differences = getattr(prediction, 'key_differences', [])
            if isinstance(key_differences, str):
                key_differences = [d.strip() for d in key_differences.split(',')]

            improvement_suggestions = getattr(prediction, 'improvement_suggestions', '')

            latency_ms = (time.time() - start_time) * 1000

            return {
                "winner": winner,
                "margin": margin,
                "a_strengths": a_strengths[:3],
                "b_strengths": b_strengths[:3],
                "key_differences": key_differences[:3],
                "improvement_suggestions": improvement_suggestions,
                "latency_ms": latency_ms
            }

        except Exception as e:
            logger.error(f"Comparison failed: {e}")
            return {
                "winner": "tie",
                "margin": 0.5,
                "a_strengths": [],
                "b_strengths": [],
                "key_differences": [],
                "improvement_suggestions": f"Comparison error: {str(e)}",
                "latency_ms": (time.time() - start_time) * 1000
            }

    def meta_evaluate(
        self,
        original_text: str,
        evaluation: str
    ) -> Dict[str, Any]:
        """
        Evaluate the quality of an evaluation.

        Args:
            original_text: Original text that was evaluated
            evaluation: The evaluation to assess

        Returns:
            Meta-evaluation results
        """
        start_time = time.time()

        try:
            # Run meta-evaluation
            prediction = self.meta_evaluator(
                original_text=original_text,
                evaluation=evaluation
            )

            # Extract scores
            evaluation_quality = self._validate_score(
                getattr(prediction, 'evaluation_quality', 0.5)
            )
            thoroughness = self._validate_score(
                getattr(prediction, 'thoroughness', 0.5)
            )
            fairness = self._validate_score(
                getattr(prediction, 'fairness', 0.5)
            )
            justification_quality = self._validate_score(
                getattr(prediction, 'justification_quality', 0.5)
            )

            # Extract lists
            missing_aspects = getattr(prediction, 'missing_aspects', [])
            if isinstance(missing_aspects, str):
                missing_aspects = [a.strip() for a in missing_aspects.split(',')]

            evaluation_improvements = getattr(prediction, 'evaluation_improvements', [])
            if isinstance(evaluation_improvements, str):
                evaluation_improvements = [i.strip() for i in evaluation_improvements.split(',')]

            latency_ms = (time.time() - start_time) * 1000

            return {
                "evaluation_quality": evaluation_quality,
                "thoroughness": thoroughness,
                "fairness": fairness,
                "justification_quality": justification_quality,
                "missing_aspects": missing_aspects[:3],
                "evaluation_improvements": evaluation_improvements[:3],
                "overall_meta_score": (evaluation_quality + thoroughness + fairness + justification_quality) / 4,
                "latency_ms": latency_ms
            }

        except Exception as e:
            logger.error(f"Meta-evaluation failed: {e}")
            return {
                "evaluation_quality": 0.0,
                "thoroughness": 0.0,
                "fairness": 0.0,
                "justification_quality": 0.0,
                "missing_aspects": [],
                "evaluation_improvements": [f"Error: {str(e)}"],
                "overall_meta_score": 0.0,
                "latency_ms": (time.time() - start_time) * 1000
            }


# Convenience functions for different configurations
class BasicEvaluationProgram(EvaluationProgram):
    """Basic evaluation using Predict."""
    def __init__(self):
        super().__init__(use_chain_of_thought=False)


class ChainOfThoughtEvaluationProgram(EvaluationProgram):
    """Evaluation with Chain of Thought reasoning."""
    def __init__(self):
        super().__init__(use_chain_of_thought=True)


class OptimizedEvaluationProgram(EvaluationProgram):
    """Placeholder for optimized evaluation (to be implemented in Day 3)."""
    def __init__(self):
        super().__init__(use_chain_of_thought=True)
        # Optimization will be added in Day 3