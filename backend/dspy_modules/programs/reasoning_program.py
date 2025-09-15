"""
DSPy Reasoning Program using ReasoningSignature.

This module implements step-by-step reasoning using DSPy's Predict module
with confidence calculation based on reasoning steps.
"""

import os
import re
import time
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
import dspy
from dspy import Predict, ChainOfThought, ProgramOfThought, Module

# Import our signatures
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from backend.dspy_modules.signatures.reasoning import (
    ReasoningSignature,
    MathReasoningSignature,
    LogicalReasoningSignature,
    CausalReasoningSignature,
    ReasoningStep,
    ReasoningOutput
)

logger = logging.getLogger(__name__)


@dataclass
class ReasoningProgramOutput:
    """Structured output for reasoning program."""
    reasoning_steps: List[str]
    detailed_steps: List[Dict[str, Any]]
    solution: str
    confidence: float
    approach: str
    assumptions: List[str]
    step_confidence_scores: List[float]
    overall_confidence: float
    latency_ms: float
    tokens_used: int
    cost_usd: float
    model_used: str
    dspy_method: str
    validation_passed: bool


class ReasoningProgram(Module):
    """
    DSPy program for step-by-step reasoning using ReasoningSignature.

    This program handles reasoning tasks with confidence calculation
    based on the quality and consistency of reasoning steps.
    """

    def __init__(
        self,
        use_chain_of_thought: bool = True,  # Default to CoT for reasoning
        use_program_of_thought: bool = False,
        signature_type: str = "general",  # general, math, logical, causal
        model: Optional[str] = None,
        temperature: float = 0.3,  # Lower for logical consistency
        max_tokens: int = 1500
    ):
        """
        Initialize the reasoning program.

        Args:
            use_chain_of_thought: Whether to use ChainOfThought
            use_program_of_thought: Whether to use ProgramOfThought (for code/math)
            signature_type: Type of reasoning signature to use
            model: Model name (if None, uses configured default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        """
        super().__init__()

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_chain_of_thought = use_chain_of_thought
        self.use_program_of_thought = use_program_of_thought

        # Select signature based on type
        signature_map = {
            "general": ReasoningSignature,
            "math": MathReasoningSignature,
            "logical": LogicalReasoningSignature,
            "causal": CausalReasoningSignature
        }
        signature = signature_map.get(signature_type, ReasoningSignature)
        self.signature_type = signature_type

        # Initialize DSPy module
        if use_program_of_thought:
            self.predictor = ProgramOfThought(signature)
            self.dspy_method = "ProgramOfThought"
        elif use_chain_of_thought:
            self.predictor = ChainOfThought(signature)
            self.dspy_method = "ChainOfThought"
        else:
            self.predictor = Predict(signature)
            self.dspy_method = "Predict"

        # Track usage
        self.last_usage = {}

    def forward(
        self,
        problem: str,
        problem_type: Optional[str] = None,
        constraints: Optional[str] = None
    ) -> dspy.Prediction:
        """
        Forward pass through the reasoning predictor.

        Args:
            problem: Problem statement to solve
            problem_type: Optional problem type hint
            constraints: Optional constraints or requirements

        Returns:
            dspy.Prediction with reasoning results
        """
        # Build inputs - always include all fields to avoid DSPy warnings
        inputs = {
            "problem": problem,
            "problem_type": problem_type,
            "constraints": constraints
        }

        # Call predictor
        prediction = self.predictor(**inputs)

        # Store usage if available
        if hasattr(prediction, '_usage'):
            self.last_usage = prediction._usage

        return prediction

    def _parse_reasoning_steps(self, steps_data: Any) -> Tuple[List[str], List[Dict]]:
        """
        Parse reasoning steps from various formats.

        Args:
            steps_data: Steps data (could be list, string, etc.)

        Returns:
            Tuple of (simple step list, detailed step list)
        """
        simple_steps = []
        detailed_steps = []

        # Handle list of strings
        if isinstance(steps_data, list):
            for i, step in enumerate(steps_data, 1):
                if isinstance(step, str):
                    simple_steps.append(step)
                    detailed_steps.append({
                        "step_number": i,
                        "description": step,
                        "reasoning": step,
                        "confidence": 0.8  # Default confidence
                    })
                elif isinstance(step, dict):
                    desc = step.get("description", f"Step {i}")
                    simple_steps.append(desc)
                    detailed_steps.append({
                        "step_number": step.get("step_number", i),
                        "description": desc,
                        "reasoning": step.get("reasoning", desc),
                        "result": step.get("result"),
                        "confidence": step.get("confidence", 0.8)
                    })

        # Handle string format
        elif isinstance(steps_data, str):
            # Try to extract numbered steps
            step_pattern = re.compile(
                r'(?:Step\s+)?(\d+)[.:]\s*(.+?)(?=(?:Step\s+)?\d+[.:]|$)',
                re.IGNORECASE | re.DOTALL
            )
            matches = step_pattern.findall(steps_data)

            if matches:
                for step_num, step_text in matches:
                    step_text = step_text.strip()
                    simple_steps.append(step_text)
                    detailed_steps.append({
                        "step_number": int(step_num),
                        "description": step_text[:100],  # First 100 chars
                        "reasoning": step_text,
                        "confidence": 0.8
                    })
            else:
                # Split by newlines as fallback
                lines = [line.strip() for line in steps_data.split('\n') if line.strip()]
                for i, line in enumerate(lines, 1):
                    simple_steps.append(line)
                    detailed_steps.append({
                        "step_number": i,
                        "description": line,
                        "reasoning": line,
                        "confidence": 0.7
                    })

        # Ensure we have at least one step
        if not simple_steps:
            simple_steps = ["Problem analyzed and solution determined"]
            detailed_steps = [{
                "step_number": 1,
                "description": "Direct solution",
                "reasoning": "The solution was determined directly",
                "confidence": 0.5
            }]

        return simple_steps, detailed_steps

    def _calculate_step_confidence(self, step: Dict[str, Any]) -> float:
        """
        Calculate confidence for a single reasoning step.

        Args:
            step: Step dictionary

        Returns:
            Confidence score (0.0 to 1.0)
        """
        confidence = 0.5  # Base confidence

        reasoning = step.get("reasoning", "")
        description = step.get("description", "")

        # Check for clear reasoning indicators
        if reasoning:
            # Longer reasoning typically means more thorough
            if len(reasoning) > 100:
                confidence += 0.1
            if len(reasoning) > 200:
                confidence += 0.1

            # Check for logical connectors
            logical_words = ["because", "therefore", "thus", "since", "given", "implies"]
            for word in logical_words:
                if word in reasoning.lower():
                    confidence += 0.05

            # Check for mathematical operations
            if any(op in reasoning for op in ["+", "-", "*", "/", "=", ">"]):
                confidence += 0.1

            # Check for references to previous steps
            if re.search(r'step\s+\d+', reasoning, re.IGNORECASE):
                confidence += 0.1

        # Check if step has a result
        if step.get("result"):
            confidence += 0.1

        # Cap at 1.0
        return min(1.0, confidence)

    def _calculate_overall_confidence(
        self,
        step_confidences: List[float],
        solution: str,
        base_confidence: float
    ) -> float:
        """
        Calculate overall confidence based on steps and solution.

        Args:
            step_confidences: List of step confidence scores
            solution: Final solution
            base_confidence: Base confidence from prediction

        Returns:
            Overall confidence score (0.0 to 1.0)
        """
        if not step_confidences:
            return base_confidence

        # Average step confidence
        avg_step_confidence = sum(step_confidences) / len(step_confidences)

        # Weight factors
        weights = {
            "base": 0.3,
            "steps": 0.4,
            "solution": 0.3
        }

        # Solution confidence based on length and content
        solution_confidence = 0.5
        if solution and len(solution) > 20:
            solution_confidence += 0.2
        if solution and any(char.isdigit() for char in solution):
            solution_confidence += 0.1
        if "error" in solution.lower() or "unable" in solution.lower():
            solution_confidence -= 0.3

        # Weighted average
        overall = (
            weights["base"] * base_confidence +
            weights["steps"] * avg_step_confidence +
            weights["solution"] * solution_confidence
        )

        # Penalty for too few steps
        if len(step_confidences) < 2:
            overall *= 0.8

        # Bonus for many consistent steps
        if len(step_confidences) >= 3 and avg_step_confidence > 0.7:
            overall *= 1.1

        return max(0.0, min(1.0, overall))

    def _validate_reasoning(
        self,
        steps: List[Dict],
        solution: str,
        problem: str
    ) -> bool:
        """
        Validate that reasoning is logically consistent.

        Args:
            steps: List of reasoning steps
            solution: Final solution
            problem: Original problem

        Returns:
            Whether reasoning appears valid
        """
        # Basic validation checks
        if not steps:
            return False

        if not solution or solution.lower() in ["none", "n/a", "unknown"]:
            return False

        # Check for circular reasoning
        if len(steps) > 1:
            first_step = steps[0].get("reasoning", "").lower()
            last_step = steps[-1].get("reasoning", "").lower()
            if first_step == last_step:
                return False

        # Check that solution relates to problem
        problem_words = set(problem.lower().split())
        solution_words = set(solution.lower().split())
        if not problem_words.intersection(solution_words):
            return False

        return True

    def run(
        self,
        problem: str,
        problem_type: Optional[str] = None,
        constraints: Optional[str] = None,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Run reasoning and return structured output with confidence calculation.

        Args:
            problem: Problem statement to solve
            problem_type: Optional problem type hint
            constraints: Optional constraints
            return_structured: Whether to return structured output

        Returns:
            Structured reasoning results with confidence scores
        """
        start_time = time.time()

        try:
            # Run prediction - call predictor directly to avoid forward() warning
            # Always pass all fields to avoid DSPy warnings
            prediction = self.predictor(problem=problem, problem_type=problem_type, constraints=constraints)

            # Extract outputs
            reasoning_steps_raw = getattr(prediction, 'reasoning_steps', [])
            solution = getattr(prediction, 'solution', '')
            base_confidence = float(getattr(prediction, 'confidence', 0.5))

            # Parse reasoning steps
            simple_steps, detailed_steps = self._parse_reasoning_steps(reasoning_steps_raw)

            # Calculate confidence for each step
            step_confidences = []
            for step in detailed_steps:
                step_conf = self._calculate_step_confidence(step)
                step["confidence"] = step_conf
                step_confidences.append(step_conf)

            # Calculate overall confidence
            overall_confidence = self._calculate_overall_confidence(
                step_confidences,
                solution,
                base_confidence
            )

            # Validate reasoning
            validation_passed = self._validate_reasoning(
                detailed_steps,
                solution,
                problem
            )

            # Extract approach and assumptions
            approach = "analytical"  # Default
            if problem_type:
                if "math" in problem_type.lower():
                    approach = "mathematical"
                elif "logic" in problem_type.lower():
                    approach = "logical"
                elif "causal" in problem_type.lower():
                    approach = "causal"

            assumptions = []
            # Try to extract assumptions from reasoning
            for step in detailed_steps:
                reasoning = step.get("reasoning", "")
                if "assume" in reasoning.lower() or "given" in reasoning.lower():
                    # Extract the assumption
                    assumption_match = re.search(
                        r'(?:assume|assuming|given that)\s+(.+?)(?:[,.]|$)',
                        reasoning,
                        re.IGNORECASE
                    )
                    if assumption_match:
                        assumptions.append(assumption_match.group(1).strip())

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            tokens_used = self.last_usage.get('total_tokens', 500)
            cost_usd = self._calculate_cost(tokens_used)

            # Create output
            output = ReasoningProgramOutput(
                reasoning_steps=simple_steps,
                detailed_steps=detailed_steps,
                solution=solution,
                confidence=base_confidence,
                approach=approach,
                assumptions=assumptions,
                step_confidence_scores=step_confidences,
                overall_confidence=overall_confidence,
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                model_used=self.model or "default",
                dspy_method=self.dspy_method,
                validation_passed=validation_passed
            )

            if return_structured:
                return asdict(output)
            else:
                return output

        except Exception as e:
            logger.error(f"Reasoning failed: {e}")
            # Return error output
            return {
                "reasoning_steps": ["Error: Unable to complete reasoning"],
                "detailed_steps": [],
                "solution": f"Error: {str(e)}",
                "confidence": 0.0,
                "approach": "failed",
                "assumptions": [],
                "step_confidence_scores": [],
                "overall_confidence": 0.0,
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": 0,
                "cost_usd": 0.0,
                "model_used": self.model or "default",
                "dspy_method": self.dspy_method,
                "validation_passed": False,
                "error": str(e)
            }

    def batch_run(
        self,
        problems: List[Dict[str, Any]],
        return_structured: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Run reasoning on multiple problems.

        Args:
            problems: List of problem dictionaries
            return_structured: Whether to return structured output

        Returns:
            List of reasoning results
        """
        results = []
        for item in problems:
            if isinstance(item, str):
                result = self.run(item, return_structured=return_structured)
            else:
                result = self.run(
                    problem=item.get("problem", ""),
                    problem_type=item.get("type"),
                    constraints=item.get("constraints"),
                    return_structured=return_structured
                )
            results.append(result)
        return results

    def _calculate_cost(self, tokens: int) -> float:
        """
        Calculate approximate cost based on tokens used.

        Args:
            tokens: Number of tokens used

        Returns:
            Cost in USD
        """
        cost_per_million = {
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
            "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
        }

        rate = 0.18
        if self.model:
            for model_name, model_rate in cost_per_million.items():
                if model_name in self.model:
                    rate = model_rate
                    break

        return (tokens / 1_000_000) * rate


class ConfiguredReasoningProgram:
    """
    Factory class for creating configured reasoning programs with Together.ai.
    """

    @staticmethod
    def create_with_together(
        api_key: Optional[str] = None,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.3,
        max_tokens: int = 1500,
        use_chain_of_thought: bool = True,
        signature_type: str = "general"
    ) -> ReasoningProgram:
        """
        Create a reasoning program configured with Together.ai.

        Args:
            api_key: Together.ai API key
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            use_chain_of_thought: Whether to use ChainOfThought
            signature_type: Type of reasoning signature

        Returns:
            Configured ReasoningProgram
        """
        # Get API key
        if not api_key:
            api_key = os.getenv("TOGETHER_API_KEY")

        if not api_key:
            raise ValueError("TOGETHER_API_KEY not found")

        # Configure DSPy with Together.ai
        os.environ["TOGETHERAI_API_KEY"] = api_key

        # Configure language model
        lm = dspy.LM(
            model=f"together_ai/{model}",
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # Configure DSPy settings
        dspy.settings.configure(lm=lm)

        # Create and return program
        return ReasoningProgram(
            use_chain_of_thought=use_chain_of_thought,
            signature_type=signature_type,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )


# Example usage and testing
def main():
    """Example usage of the reasoning program."""
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 60)
    print("DSPy Reasoning Program")
    print("=" * 60)

    # Create program with Together.ai
    program = ConfiguredReasoningProgram.create_with_together(
        use_chain_of_thought=True,
        signature_type="general"
    )

    # Test problems
    test_problems = [
        {
            "problem": "If a train travels 120 miles in 2 hours, what is its average speed?",
            "type": "mathematical"
        },
        {
            "problem": "All mammals are warm-blooded. Whales are mammals. What can we conclude about whales?",
            "type": "logical"
        },
        {
            "problem": "How would you design a system to track inventory in a warehouse?",
            "type": "analytical"
        }
    ]

    for i, test in enumerate(test_problems, 1):
        print(f"\n{i}. Problem: {test['problem']}")
        print("-" * 40)

        result = program.run(
            problem=test["problem"],
            problem_type=test.get("type")
        )

        print(f"Approach: {result['approach']}")
        print(f"\nReasoning Steps ({len(result['reasoning_steps'])}):")
        for j, step in enumerate(result['reasoning_steps'][:3], 1):
            conf = result['step_confidence_scores'][j-1] if j-1 < len(result['step_confidence_scores']) else 0
            print(f"  {j}. {step[:80]}... (conf: {conf:.2f})")

        print(f"\nSolution: {result['solution'][:150]}...")
        print(f"\nConfidence Metrics:")
        print(f"  Base confidence: {result['confidence']:.2f}")
        print(f"  Overall confidence: {result['overall_confidence']:.2f}")
        print(f"  Validation passed: {result['validation_passed']}")

        if result['assumptions']:
            print(f"\nAssumptions: {result['assumptions']}")

        print(f"\nMethod: {result['dspy_method']}")
        print(f"Latency: {result['latency_ms']:.2f}ms")
        print(f"Cost: ${result['cost_usd']:.6f}")

    # Test with ProgramOfThought for mathematical problem
    print("\n" + "=" * 60)
    print("Testing ProgramOfThought for Math")
    print("=" * 60)

    math_program = ReasoningProgram(
        use_program_of_thought=True,
        signature_type="math"
    )

    math_result = math_program.run(
        problem="Calculate the compound interest on $1000 at 5% annual rate for 3 years",
        problem_type="mathematical"
    )

    print(f"Solution: {math_result['solution']}")
    print(f"Overall confidence: {math_result['overall_confidence']:.2f}")


if __name__ == "__main__":
    main()