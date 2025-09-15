"""
Baseline sentiment analysis using direct Together.ai API calls.

This module implements sentiment analysis using manual prompt engineering
without DSPy framework, for comparison purposes.
"""

import json
import re
import time
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import asyncio
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
import logging

logger = logging.getLogger(__name__)


@dataclass
class SentimentResult:
    """Structured result for sentiment analysis."""
    sentiment: str  # positive, negative, or neutral
    confidence: float  # 0.0 to 1.0
    reasoning: str
    raw_response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float


class BaselineSentimentAnalyzer:
    """
    Baseline sentiment analyzer using manual prompt engineering.

    This implementation uses carefully crafted prompts and manual parsing
    to achieve sentiment analysis without DSPy's automatic optimization.
    """

    # Manual prompt template - carefully engineered through trial and error
    PROMPT_TEMPLATE = """You are an expert sentiment analysis system. Analyze the sentiment of the given text and provide a detailed assessment.

Text to analyze: "{text}"

Instructions:
1. Carefully read and understand the text
2. Identify emotional indicators, tone, and context
3. Determine the overall sentiment
4. Provide your confidence level
5. Explain your reasoning step-by-step

Your response MUST follow this EXACT format:
SENTIMENT: [exactly one of: positive, negative, neutral]
CONFIDENCE: [decimal number between 0.0 and 1.0]
REASONING: [detailed multi-step explanation of your analysis]

Example response format:
SENTIMENT: positive
CONFIDENCE: 0.85
REASONING: The text contains several positive indicators. First, the use of words like "excellent" and "wonderful" clearly convey positive emotions. Second, the enthusiastic tone suggests satisfaction. Third, there are no negative qualifiers that would diminish the positive sentiment.

Now analyze the given text and respond in the exact format specified above."""

    # Alternative prompt for comparison
    PROMPT_TEMPLATE_V2 = """Analyze the sentiment of this text: "{text}"

Return a JSON object with these exact fields:
{{
  "sentiment": "positive" or "negative" or "neutral",
  "confidence": 0.0 to 1.0,
  "reasoning": "explanation here"
}}"""

    def __init__(
        self,
        api_key: str,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.3,  # Lower temperature for more consistent output
        max_tokens: int = 500,
        api_base: str = "https://api.together.xyz/v1",
        use_json_prompt: bool = False
    ):
        """
        Initialize the baseline sentiment analyzer.

        Args:
            api_key: Together.ai API key
            model: Model to use for analysis
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens: Maximum tokens in response
            api_base: Together.ai API base URL
            use_json_prompt: Whether to use JSON-formatted prompt
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base
        self.use_json_prompt = use_json_prompt

        # Cost tracking (approximate costs per million tokens)
        self.cost_per_million = {
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
            "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
        }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def _call_together_api(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        """
        Make a direct API call to Together.ai.

        Args:
            prompt: The complete prompt to send

        Returns:
            Tuple of (response text, usage statistics)
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        start_time = time.time()

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30.0
            )
            response.raise_for_status()

        latency_ms = (time.time() - start_time) * 1000
        result = response.json()

        # Extract response and usage
        text = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})

        stats = {
            "latency_ms": latency_ms,
            "tokens_used": usage.get("total_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }

        return text, stats

    def _parse_response(self, response: str) -> Tuple[str, float, str]:
        """
        Parse the LLM response to extract sentiment, confidence, and reasoning.

        Args:
            response: Raw LLM response

        Returns:
            Tuple of (sentiment, confidence, reasoning)
        """
        if self.use_json_prompt:
            # Try to parse as JSON
            try:
                # Extract JSON from response (handle markdown code blocks)
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group())
                    return (
                        data.get("sentiment", "neutral").lower(),
                        float(data.get("confidence", 0.5)),
                        data.get("reasoning", "No reasoning provided")
                    )
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Failed to parse JSON response: {e}")

        # Parse structured text format
        sentiment_match = re.search(
            r'SENTIMENT:\s*(\w+)',
            response,
            re.IGNORECASE
        )
        confidence_match = re.search(
            r'CONFIDENCE:\s*([\d.]+)',
            response,
            re.IGNORECASE
        )
        reasoning_match = re.search(
            r'REASONING:\s*(.+?)(?:$|\n\n)',
            response,
            re.IGNORECASE | re.DOTALL
        )

        # Extract values with fallbacks
        sentiment = "neutral"
        if sentiment_match:
            sent = sentiment_match.group(1).lower()
            if sent in ["positive", "negative", "neutral"]:
                sentiment = sent

        confidence = 0.5
        if confidence_match:
            try:
                conf = float(confidence_match.group(1))
                confidence = max(0.0, min(1.0, conf))  # Clamp to [0, 1]
            except ValueError:
                pass

        reasoning = "Unable to extract reasoning from response."
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        return sentiment, confidence, reasoning

    def _calculate_cost(self, tokens: int) -> float:
        """
        Calculate the cost based on tokens used.

        Args:
            tokens: Total tokens used

        Returns:
            Cost in USD
        """
        rate = self.cost_per_million.get(self.model, 0.18)
        return (tokens / 1_000_000) * rate

    async def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of the given text.

        Args:
            text: Text to analyze

        Returns:
            SentimentResult with analysis details
        """
        # Prepare prompt
        if self.use_json_prompt:
            prompt = self.PROMPT_TEMPLATE_V2.format(text=text)
        else:
            prompt = self.PROMPT_TEMPLATE.format(text=text)

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            sentiment, confidence, reasoning = self._parse_response(response)

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return SentimentResult(
                sentiment=sentiment,
                confidence=confidence,
                reasoning=reasoning,
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost
            )

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            # Return a default result on error
            return SentimentResult(
                sentiment="neutral",
                confidence=0.0,
                reasoning=f"Analysis failed: {str(e)}",
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0
            )

    async def analyze_batch(
        self,
        texts: list[str],
        max_concurrent: int = 5
    ) -> list[SentimentResult]:
        """
        Analyze multiple texts concurrently.

        Args:
            texts: List of texts to analyze
            max_concurrent: Maximum concurrent API calls

        Returns:
            List of SentimentResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def analyze_with_limit(text: str) -> SentimentResult:
            async with semaphore:
                return await self.analyze(text)

        tasks = [analyze_with_limit(text) for text in texts]
        return await asyncio.gather(*tasks)


class BaselineComparison:
    """
    Utilities for comparing baseline vs DSPy implementations.
    """

    @staticmethod
    def compare_results(
        baseline_result: SentimentResult,
        dspy_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Compare baseline and DSPy results.

        Args:
            baseline_result: Result from baseline implementation
            dspy_result: Result from DSPy implementation

        Returns:
            Comparison metrics
        """
        comparison = {
            "sentiment_match": baseline_result.sentiment == dspy_result.get("sentiment"),
            "confidence_diff": abs(
                baseline_result.confidence - dspy_result.get("confidence", 0)
            ),
            "baseline_latency_ms": baseline_result.latency_ms,
            "dspy_latency_ms": dspy_result.get("latency_ms", 0),
            "baseline_tokens": baseline_result.tokens_used,
            "dspy_tokens": dspy_result.get("tokens_used", 0),
            "baseline_cost": baseline_result.cost_usd,
            "dspy_cost": dspy_result.get("cost_usd", 0),
            "reasoning_length_baseline": len(baseline_result.reasoning),
            "reasoning_length_dspy": len(dspy_result.get("reasoning", "")),
        }

        # Calculate efficiency metrics
        if baseline_result.latency_ms > 0:
            comparison["speed_improvement"] = (
                (baseline_result.latency_ms - dspy_result.get("latency_ms", 0))
                / baseline_result.latency_ms
            ) * 100

        if baseline_result.cost_usd > 0:
            comparison["cost_improvement"] = (
                (baseline_result.cost_usd - dspy_result.get("cost_usd", 0))
                / baseline_result.cost_usd
            ) * 100

        return comparison


# Example usage and testing
async def main():
    """Example usage of the baseline sentiment analyzer."""
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("TOGETHER_API_KEY")

    if not api_key:
        print("Please set TOGETHER_API_KEY in your .env file")
        return

    # Initialize analyzer
    analyzer = BaselineSentimentAnalyzer(api_key=api_key)

    # Test texts
    test_texts = [
        "I absolutely love this product! It exceeded all my expectations.",
        "This is terrible. Complete waste of money and time.",
        "The product is okay. Nothing special but does the job.",
        "Mixed feelings about this. Some parts are great but others disappointing.",
    ]

    print("=" * 60)
    print("Baseline Sentiment Analysis Results")
    print("=" * 60)

    for text in test_texts:
        result = await analyzer.analyze(text)
        print(f"\nText: {text[:50]}...")
        print(f"Sentiment: {result.sentiment}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Reasoning: {result.reasoning[:100]}...")
        print(f"Latency: {result.latency_ms:.2f}ms")
        print(f"Tokens: {result.tokens_used}")
        print(f"Cost: ${result.cost_usd:.6f}")

    # Batch analysis
    print("\n" + "=" * 60)
    print("Batch Analysis")
    print("=" * 60)

    batch_results = await analyzer.analyze_batch(test_texts)
    total_cost = sum(r.cost_usd for r in batch_results)
    avg_latency = sum(r.latency_ms for r in batch_results) / len(batch_results)

    print(f"Analyzed {len(batch_results)} texts")
    print(f"Total cost: ${total_cost:.6f}")
    print(f"Average latency: {avg_latency:.2f}ms")


if __name__ == "__main__":
    asyncio.run(main())