"""
DSPy Q&A Generation Program using QASignature.

This module implements question-answer pair generation using DSPy's Predict module
with JSON validation and robust error handling.
"""

import os
import json
import re
import time
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
import dspy
from dspy import Predict, ChainOfThought, Module

# Import our signatures
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from backend.dspy_modules.signatures.qa import (
    QASignature,
    AdvancedQASignature,
    ConversationalQASignature,
    QAPair,
    QAOutput
)

logger = logging.getLogger(__name__)


@dataclass
class QAGenerationOutput:
    """Structured output for Q&A generation."""
    qa_pairs: List[Dict[str, Any]]
    total_pairs: int
    average_relevance: float
    context_coverage: float
    latency_ms: float
    tokens_used: int
    cost_usd: float
    model_used: str
    dspy_method: str
    parsing_errors: List[str]
    json_valid: bool


class QAProgram(Module):
    """
    DSPy program for Q&A generation using QASignature.

    This program handles JSON parsing, validation, and edge cases
    to ensure reliable Q&A pair generation.
    """

    def __init__(
        self,
        use_chain_of_thought: bool = False,
        use_advanced_signature: bool = False,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1500,
        strict_json: bool = True
    ):
        """
        Initialize the Q&A generation program.

        Args:
            use_chain_of_thought: Whether to use ChainOfThought
            use_advanced_signature: Whether to use AdvancedQASignature
            model: Model name (if None, uses configured default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            strict_json: Whether to enforce strict JSON validation
        """
        super().__init__()

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_chain_of_thought = use_chain_of_thought
        self.strict_json = strict_json

        # Select signature
        if use_advanced_signature:
            signature = AdvancedQASignature
            self.signature_type = "AdvancedQASignature"
        else:
            signature = QASignature
            self.signature_type = "QASignature"

        # Initialize DSPy module
        if use_chain_of_thought:
            self.predictor = ChainOfThought(signature)
            self.dspy_method = "ChainOfThought"
        else:
            self.predictor = Predict(signature)
            self.dspy_method = "Predict"

        # Track usage
        self.last_usage = {}

    def forward(
        self,
        context: str,
        num_pairs: int = 5,
        focus_areas: Optional[str] = None
    ) -> dspy.Prediction:
        """
        Forward pass through the Q&A predictor.

        Args:
            context: Source text for Q&A generation
            num_pairs: Number of Q&A pairs to generate
            focus_areas: Optional focus areas for questions

        Returns:
            dspy.Prediction with Q&A generation results
        """
        # Build inputs - always include all fields to avoid DSPy warnings
        inputs = {
            "context": context,
            "num_pairs": num_pairs,
            "focus_areas": focus_areas  # Include even if None
        }

        # Call predictor
        prediction = self.predictor(**inputs)

        # Store usage if available
        if hasattr(prediction, '_usage'):
            self.last_usage = prediction._usage

        return prediction

    def _parse_json_safely(self, json_str: str) -> Tuple[List[Dict], List[str]]:
        """
        Safely parse JSON with multiple fallback strategies.

        Args:
            json_str: String that should contain JSON

        Returns:
            Tuple of (parsed Q&A pairs, parsing errors)
        """
        qa_pairs = []
        errors = []

        # Strategy 1: Direct JSON parsing
        try:
            data = json.loads(json_str)
            if isinstance(data, list):
                qa_pairs = data
            elif isinstance(data, dict) and "qa_pairs" in data:
                qa_pairs = data["qa_pairs"]
            elif isinstance(data, dict) and "questions" in data:
                qa_pairs = data["questions"]
            return qa_pairs, errors
        except json.JSONDecodeError as e:
            errors.append(f"Direct JSON parsing failed: {e}")

        # Strategy 2: Extract JSON array from text
        try:
            json_match = re.search(r'\[.*\]', json_str, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                if isinstance(data, list):
                    return data, errors
        except json.JSONDecodeError as e:
            errors.append(f"Array extraction failed: {e}")

        # Strategy 3: Extract JSON object from text
        try:
            json_match = re.search(r'\{.*\}', json_str, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                if "qa_pairs" in data:
                    return data["qa_pairs"], errors
                elif "questions" in data:
                    return data["questions"], errors
                else:
                    # Treat single object as one Q&A pair
                    return [data], errors
        except json.JSONDecodeError as e:
            errors.append(f"Object extraction failed: {e}")

        # Strategy 4: Fix common JSON issues
        try:
            # Fix single quotes
            fixed = json_str.replace("'", '"')
            # Fix trailing commas
            fixed = re.sub(r',\s*}', '}', fixed)
            fixed = re.sub(r',\s*\]', ']', fixed)
            # Try parsing again
            data = json.loads(fixed)
            if isinstance(data, list):
                return data, errors + ["Used JSON fixing strategy"]
        except:
            errors.append("JSON fixing strategy failed")

        # Strategy 5: Line-by-line parsing
        try:
            lines = json_str.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('[') or line.startswith('{'):
                    try:
                        data = json.loads(line)
                        if isinstance(data, list):
                            return data, errors + ["Parsed from single line"]
                        elif isinstance(data, dict):
                            return [data], errors + ["Parsed single object from line"]
                    except:
                        continue
        except:
            errors.append("Line-by-line parsing failed")

        return qa_pairs, errors

    def _parse_relevance_scores(self, scores_str: str) -> List[float]:
        """
        Parse relevance scores from string.

        Args:
            scores_str: String containing relevance scores

        Returns:
            List of float scores
        """
        scores = []

        # Try JSON parsing first
        try:
            data = json.loads(scores_str)
            if isinstance(data, list):
                scores = [float(s) for s in data]
                return scores
        except:
            pass

        # Try extracting numbers
        try:
            numbers = re.findall(r'0?\.\d+|1\.0', scores_str)
            scores = [float(n) for n in numbers]
        except:
            pass

        return scores

    def _validate_qa_pairs(self, qa_pairs: List[Dict]) -> List[Dict]:
        """
        Validate and clean Q&A pairs.

        Args:
            qa_pairs: List of Q&A pair dictionaries

        Returns:
            Validated and cleaned Q&A pairs
        """
        validated = []

        for pair in qa_pairs:
            if not isinstance(pair, dict):
                continue

            # Extract fields with various possible keys
            question = (
                pair.get("question") or
                pair.get("q") or
                pair.get("Q") or
                ""
            )

            answer = (
                pair.get("answer") or
                pair.get("a") or
                pair.get("A") or
                ""
            )

            relevance = pair.get("relevance_score", pair.get("relevance", 0.7))
            if isinstance(relevance, str):
                try:
                    relevance = float(relevance)
                except:
                    relevance = 0.7

            difficulty = pair.get("difficulty", "medium")
            if difficulty not in ["easy", "medium", "hard"]:
                difficulty = "medium"

            question_type = pair.get("question_type", "factual")

            # Validate content
            if question and answer:
                validated.append({
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "relevance_score": max(0.0, min(1.0, relevance)),
                    "difficulty": difficulty,
                    "question_type": question_type
                })

        return validated

    def _estimate_coverage(self, qa_pairs: List[Dict], context: str) -> float:
        """
        Estimate how well Q&A pairs cover the context.

        Args:
            qa_pairs: List of Q&A pairs
            context: Original context

        Returns:
            Coverage score from 0.0 to 1.0
        """
        if not qa_pairs:
            return 0.0

        context_words = set(context.lower().split())
        qa_words = set()

        for pair in qa_pairs:
            question = pair.get("question", "").lower()
            answer = pair.get("answer", "").lower()
            qa_words.update(question.split())
            qa_words.update(answer.split())

        if not context_words:
            return 0.5

        overlap = len(context_words.intersection(qa_words))
        coverage = overlap / len(context_words)

        return min(1.0, coverage * 1.5)  # Scale up slightly

    def run(
        self,
        context: str,
        num_pairs: int = 5,
        focus_areas: Optional[str] = None,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Run Q&A generation and return structured output.

        Args:
            context: Source text for Q&A generation
            num_pairs: Number of Q&A pairs to generate
            focus_areas: Optional focus areas
            return_structured: Whether to return structured output

        Returns:
            Structured Q&A generation results
        """
        start_time = time.time()
        parsing_errors = []

        try:
            # Run prediction - call predictor directly to avoid forward() warning
            # Always pass all fields to avoid DSPy warnings about missing inputs
            prediction = self.predictor(context=context, num_pairs=num_pairs, focus_areas=focus_areas)

            # Extract outputs
            questions_json = getattr(prediction, 'questions', '[]')
            relevance_json = getattr(prediction, 'relevance_scores', '[]')
            coverage_analysis = getattr(prediction, 'coverage_analysis', '')

            # Parse Q&A pairs with fallback strategies
            qa_pairs, json_errors = self._parse_json_safely(questions_json)
            parsing_errors.extend(json_errors)

            # Parse relevance scores
            relevance_scores = self._parse_relevance_scores(relevance_json)

            # Validate Q&A pairs
            if self.strict_json:
                qa_pairs = self._validate_qa_pairs(qa_pairs)

            # Add relevance scores if not present
            if relevance_scores and len(relevance_scores) == len(qa_pairs):
                for i, pair in enumerate(qa_pairs):
                    if "relevance_score" not in pair:
                        pair["relevance_score"] = relevance_scores[i]

            # Ensure all pairs have relevance scores
            for pair in qa_pairs:
                if "relevance_score" not in pair:
                    pair["relevance_score"] = 0.7  # Default

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            total_pairs = len(qa_pairs)

            average_relevance = (
                sum(p.get("relevance_score", 0.7) for p in qa_pairs) / total_pairs
                if total_pairs > 0 else 0.0
            )

            context_coverage = self._estimate_coverage(qa_pairs, context)

            # Calculate cost
            tokens_used = self.last_usage.get('total_tokens', 500)
            cost_usd = self._calculate_cost(tokens_used)

            # Create output
            output = QAGenerationOutput(
                qa_pairs=qa_pairs,
                total_pairs=total_pairs,
                average_relevance=average_relevance,
                context_coverage=context_coverage,
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                model_used=self.model or "default",
                dspy_method=self.dspy_method,
                parsing_errors=parsing_errors,
                json_valid=len(parsing_errors) == 0
            )

            if return_structured:
                return asdict(output)
            else:
                return output

        except Exception as e:
            logger.error(f"Q&A generation failed: {e}")
            parsing_errors.append(str(e))

            # Return error output
            return {
                "qa_pairs": [],
                "total_pairs": 0,
                "average_relevance": 0.0,
                "context_coverage": 0.0,
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": 0,
                "cost_usd": 0.0,
                "model_used": self.model or "default",
                "dspy_method": self.dspy_method,
                "parsing_errors": parsing_errors,
                "json_valid": False,
                "error": str(e)
            }

    def batch_run(
        self,
        contexts: List[Dict[str, Any]],
        return_structured: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Run Q&A generation on multiple contexts.

        Args:
            contexts: List of context dictionaries with 'context', 'num_pairs', 'focus_areas'
            return_structured: Whether to return structured output

        Returns:
            List of Q&A generation results
        """
        results = []
        for item in contexts:
            if isinstance(item, str):
                result = self.run(item, return_structured=return_structured)
            else:
                result = self.run(
                    context=item.get("context", ""),
                    num_pairs=item.get("num_pairs", 5),
                    focus_areas=item.get("focus_areas"),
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
        # Approximate costs per million tokens
        cost_per_million = {
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
            "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
        }

        rate = 0.18  # Default
        if self.model:
            for model_name, model_rate in cost_per_million.items():
                if model_name in self.model:
                    rate = model_rate
                    break

        return (tokens / 1_000_000) * rate


class ConfiguredQAProgram:
    """
    Factory class for creating configured Q&A programs with Together.ai.
    """

    @staticmethod
    def create_with_together(
        api_key: Optional[str] = None,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.7,
        max_tokens: int = 1500,
        use_chain_of_thought: bool = False,
        strict_json: bool = True
    ) -> QAProgram:
        """
        Create a Q&A program configured with Together.ai.

        Args:
            api_key: Together.ai API key (uses env if not provided)
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            use_chain_of_thought: Whether to use ChainOfThought
            strict_json: Whether to enforce strict JSON validation

        Returns:
            Configured QAProgram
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
        return QAProgram(
            use_chain_of_thought=use_chain_of_thought,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            strict_json=strict_json
        )


# Example usage and testing
def main():
    """Example usage of the Q&A program."""
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 60)
    print("DSPy Q&A Generation Program")
    print("=" * 60)

    # Create program with Together.ai
    program = ConfiguredQAProgram.create_with_together(
        use_chain_of_thought=False,
        strict_json=True
    )

    # Test context
    test_context = """
    Python is a high-level, interpreted programming language known for its
    simplicity and readability. Created by Guido van Rossum and first released
    in 1991, Python emphasizes code readability with its notable use of
    significant whitespace. The language supports multiple programming paradigms,
    including procedural, object-oriented, and functional programming.
    """

    print("\n1. Basic Q&A Generation")
    print("-" * 40)

    result = program.run(
        context=test_context,
        num_pairs=3
    )

    print(f"Generated {result['total_pairs']} Q&A pairs")
    print(f"Average relevance: {result['average_relevance']:.2f}")
    print(f"Context coverage: {result['context_coverage']:.2%}")
    print(f"JSON valid: {result['json_valid']}")

    for i, qa in enumerate(result['qa_pairs'][:3], 1):
        print(f"\nQ{i}: {qa.get('question', 'N/A')}")
        print(f"A{i}: {qa.get('answer', 'N/A')[:100]}...")
        print(f"Relevance: {qa.get('relevance_score', 0):.2f}")

    print(f"\nMethod: {result['dspy_method']}")
    print(f"Latency: {result['latency_ms']:.2f}ms")
    print(f"Cost: ${result['cost_usd']:.6f}")

    if result['parsing_errors']:
        print(f"Parsing notes: {result['parsing_errors'][:2]}")

    # Test with focus areas
    print("\n2. Focused Q&A Generation")
    print("-" * 40)

    focused_result = program.run(
        context=test_context,
        num_pairs=2,
        focus_areas="Python's creator and history"
    )

    print(f"Generated {focused_result['total_pairs']} focused Q&A pairs")
    for i, qa in enumerate(focused_result['qa_pairs'], 1):
        print(f"  Q{i}: {qa.get('question', 'N/A')[:80]}...")

    # Test edge cases
    print("\n3. Edge Case: Short Context")
    print("-" * 40)

    edge_result = program.run(
        context="Python was created in 1991.",
        num_pairs=2
    )

    print(f"Generated {edge_result['total_pairs']} pairs from short context")
    print(f"Coverage: {edge_result['context_coverage']:.2%}")


if __name__ == "__main__":
    main()