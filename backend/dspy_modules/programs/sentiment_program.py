"""
DSPy Sentiment Analysis Program using SentimentSignature.

This module implements sentiment analysis using DSPy's Predict module
with automatic prompt optimization capabilities.
"""

import os
import time
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
import dspy
from dspy import Predict, ChainOfThought, Module

# Import our signature
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from backend.dspy_modules.signatures.sentiment import SentimentSignature, DetailedSentimentSignature

logger = logging.getLogger(__name__)


@dataclass
class SentimentOutput:
    """Structured output for sentiment analysis."""
    sentiment: str
    confidence: float
    reasoning: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    model_used: str
    dspy_method: str


class SentimentProgram(Module):
    """
    DSPy program for sentiment analysis using SentimentSignature.

    This program demonstrates the progression from basic Predict
    to more advanced DSPy modules like ChainOfThought.
    """

    def __init__(
        self,
        use_chain_of_thought: bool = False,
        use_detailed_signature: bool = False,
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 500
    ):
        """
        Initialize the sentiment program.

        Args:
            use_chain_of_thought: Whether to use ChainOfThought instead of Predict
            use_detailed_signature: Whether to use DetailedSentimentSignature
            model: Model name (if None, uses configured default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        """
        super().__init__()

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_chain_of_thought = use_chain_of_thought

        # Select signature
        signature = DetailedSentimentSignature if use_detailed_signature else SentimentSignature

        # Initialize DSPy module
        if use_chain_of_thought:
            self.predictor = ChainOfThought(signature)
            self.dspy_method = "ChainOfThought"
        else:
            self.predictor = Predict(signature)
            self.dspy_method = "Predict"

        # Track usage for cost calculation
        self.last_usage = {}

    def forward(self, text: str) -> dspy.Prediction:
        """
        Forward pass through the sentiment predictor.

        Args:
            text: Text to analyze

        Returns:
            dspy.Prediction with sentiment analysis results
        """
        # Call the predictor
        prediction = self.predictor(text=text)

        # Store usage if available
        if hasattr(prediction, '_usage'):
            self.last_usage = prediction._usage

        return prediction

    def run(
        self,
        text: str,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Run sentiment analysis and return structured output.

        Args:
            text: Text to analyze
            return_structured: Whether to return SentimentOutput or raw dict

        Returns:
            Structured sentiment analysis results
        """
        start_time = time.time()

        try:
            # Run prediction - call predictor directly to avoid forward() warning
            prediction = self.predictor(text=text)

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000

            # Extract results
            sentiment = getattr(prediction, 'sentiment', 'neutral')
            confidence = float(getattr(prediction, 'confidence', 0.5))
            reasoning = getattr(prediction, 'reasoning', 'No reasoning provided')

            # Ensure sentiment is valid
            if sentiment not in ['positive', 'negative', 'neutral', 'mixed']:
                sentiment = 'neutral'

            # Ensure confidence is in range
            confidence = max(0.0, min(1.0, confidence))

            # Calculate cost (approximate)
            tokens_used = self.last_usage.get('total_tokens', 100)
            cost_usd = self._calculate_cost(tokens_used)

            # Create output
            output = SentimentOutput(
                sentiment=sentiment,
                confidence=confidence,
                reasoning=reasoning,
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                model_used=self.model or "default",
                dspy_method=self.dspy_method
            )

            if return_structured:
                return asdict(output)
            else:
                return output

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            # Return default error output
            return {
                "sentiment": "neutral",
                "confidence": 0.0,
                "reasoning": f"Analysis failed: {str(e)}",
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": 0,
                "cost_usd": 0.0,
                "model_used": self.model or "default",
                "dspy_method": self.dspy_method,
                "error": str(e)
            }

    def batch_run(
        self,
        texts: List[str],
        return_structured: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Run sentiment analysis on multiple texts.

        Args:
            texts: List of texts to analyze
            return_structured: Whether to return structured output

        Returns:
            List of sentiment analysis results
        """
        results = []
        for text in texts:
            result = self.run(text, return_structured)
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

        # Default rate if model not found
        rate = 0.18
        if self.model:
            for model_name, model_rate in cost_per_million.items():
                if model_name in self.model:
                    rate = model_rate
                    break

        return (tokens / 1_000_000) * rate


class ConfiguredSentimentProgram:
    """
    Factory class for creating configured sentiment programs with Together.ai.
    """

    @staticmethod
    def create_with_together(
        api_key: Optional[str] = None,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.3,
        max_tokens: int = 500,
        use_chain_of_thought: bool = False
    ) -> SentimentProgram:
        """
        Create a sentiment program configured with Together.ai.

        Args:
            api_key: Together.ai API key (uses env if not provided)
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            use_chain_of_thought: Whether to use ChainOfThought

        Returns:
            Configured SentimentProgram
        """
        # Get API key
        if not api_key:
            api_key = os.getenv("TOGETHER_API_KEY")

        if not api_key:
            raise ValueError("TOGETHER_API_KEY not found")

        # Configure DSPy with Together.ai
        # Set Together API key for litellm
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
        return SentimentProgram(
            use_chain_of_thought=use_chain_of_thought,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )


# Example usage and testing
def main():
    """Example usage of the sentiment program."""
    import asyncio
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 60)
    print("DSPy Sentiment Analysis Program")
    print("=" * 60)

    # Create program with Together.ai
    program = ConfiguredSentimentProgram.create_with_together(
        use_chain_of_thought=False  # Start with basic Predict
    )

    # Test texts
    test_texts = [
        "I absolutely love this product! It exceeded all my expectations.",
        "This is terrible. Complete waste of money and time.",
        "The product is okay. Nothing special but does the job.",
        "Mixed feelings - great features but poor customer service.",
    ]

    print("\n1. Basic Predict Method")
    print("-" * 40)

    for text in test_texts:
        result = program.run(text)
        print(f"\nText: {text[:50]}...")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print(f"Reasoning: {result['reasoning'][:100]}...")
        print(f"Method: {result['dspy_method']}")
        print(f"Latency: {result['latency_ms']:.2f}ms")
        print(f"Cost: ${result['cost_usd']:.6f}")

    # Test with ChainOfThought
    print("\n2. ChainOfThought Method")
    print("-" * 40)

    cot_program = ConfiguredSentimentProgram.create_with_together(
        use_chain_of_thought=True
    )

    test_text = "The product quality is good but the shipping was delayed and customer support was unhelpful."
    result = cot_program.run(test_text)

    print(f"\nText: {test_text}")
    print(f"Sentiment: {result['sentiment']}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Reasoning: {result['reasoning'][:200]}...")
    print(f"Method: {result['dspy_method']}")

    # Batch processing
    print("\n3. Batch Processing")
    print("-" * 40)

    batch_results = program.batch_run(test_texts[:2])
    print(f"Processed {len(batch_results)} texts")
    for i, result in enumerate(batch_results, 1):
        print(f"  {i}. {result['sentiment']} (confidence: {result['confidence']:.2f})")

    # Calculate total cost
    total_cost = sum(r['cost_usd'] for r in batch_results)
    print(f"\nTotal cost for batch: ${total_cost:.6f}")


if __name__ == "__main__":
    main()