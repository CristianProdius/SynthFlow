"""
Baseline evaluation implementation using manual prompt engineering.

This module provides evaluation capabilities for assessing model outputs,
comparing responses, and generating quality metrics without using DSPy.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

import logging

logger = logging.getLogger(__name__)


@dataclass
class EvaluationCriteria:
    """Evaluation criteria for assessment."""
    name: str
    description: str
    weight: float = 1.0
    score: Optional[float] = None
    reasoning: Optional[str] = None


@dataclass
class EvaluationResult:
    """Result of evaluation process."""
    overall_score: float  # 0.0 to 1.0
    criteria_scores: List[EvaluationCriteria]
    strengths: List[str]
    weaknesses: List[str]
    suggestions: List[str]
    confidence: float
    evaluation_type: str
    raw_response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    parsing_errors: List[str] = field(default_factory=list)


class BaselineEvaluationEngine:
    """
    Baseline evaluation engine using manual prompt engineering.

    This evaluator assesses text quality, model outputs, and comparisons
    using direct API calls with carefully crafted prompts.
    """

    EVALUATION_PROMPT = """Evaluate the following text based on the given criteria.

Text to evaluate:
{text}

Evaluation criteria:
{criteria}

Provide a detailed evaluation with:
1. Score for each criterion (0.0 to 1.0)
2. Overall score (weighted average)
3. Strengths (list 2-3 main strengths)
4. Weaknesses (list 2-3 main weaknesses)
5. Suggestions for improvement (list 2-3 actionable suggestions)

Format your response as JSON:
{{
  "overall_score": 0.0-1.0,
  "criteria_scores": [
    {{"name": "criterion", "score": 0.0-1.0, "reasoning": "explanation"}}
  ],
  "strengths": ["strength1", "strength2"],
  "weaknesses": ["weakness1", "weakness2"],
  "suggestions": ["suggestion1", "suggestion2"],
  "confidence": 0.0-1.0
}}"""

    COMPARISON_PROMPT = """Compare these two responses and determine which is better.

Response A:
{response_a}

Response B:
{response_b}

Evaluation criteria:
{criteria}

Provide a detailed comparison with:
1. Scores for each response on each criterion
2. Winner (A or B) with justification
3. Key differences
4. Improvement suggestions for the weaker response

Format as JSON with overall_score being the winning margin (0.5 = tie, 1.0 = clear winner)."""

    def __init__(
        self,
        api_key: str,
        model: str = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        temperature: float = 0.3,
        max_tokens: int = 1000,
        api_base: str = "https://api.together.xyz/v1"
    ):
        """
        Initialize the baseline evaluation engine.

        Args:
            api_key: Together.ai API key
            model: Model to use for evaluation (should be high quality)
            temperature: Low temperature for consistent evaluation
            max_tokens: Maximum tokens in response
            api_base: Together.ai API base URL
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base

        # Cost tracking (using higher quality model for evaluation)
        self.cost_per_million = 0.88  # 70B model cost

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

        return text, {
            "tokens_used": usage.get("total_tokens", 0),
            "latency_ms": latency_ms
        }

    def _parse_evaluation_response(self, response: str) -> Dict[str, Any]:
        """
        Parse the evaluation response from the model.

        Args:
            response: Raw response from the model

        Returns:
            Parsed evaluation data
        """
        # Try to extract JSON from the response
        try:
            # Find JSON block
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx >= 0 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse JSON response: {e}")

        # Fallback parsing
        return {
            "overall_score": 0.5,
            "criteria_scores": [],
            "strengths": ["Unable to parse response"],
            "weaknesses": ["Parsing error occurred"],
            "suggestions": ["Review evaluation format"],
            "confidence": 0.0
        }

    def _calculate_cost(self, tokens: int) -> float:
        """Calculate the cost based on tokens used."""
        return (tokens / 1_000_000) * self.cost_per_million

    async def evaluate(
        self,
        text: str,
        criteria: Optional[List[EvaluationCriteria]] = None,
        evaluation_type: str = "quality"
    ) -> EvaluationResult:
        """
        Evaluate text based on given criteria.

        Args:
            text: Text to evaluate
            criteria: List of evaluation criteria (uses defaults if None)
            evaluation_type: Type of evaluation (quality, accuracy, completeness)

        Returns:
            Detailed evaluation result
        """
        try:
            # Use default criteria if none provided
            if criteria is None:
                criteria = [
                    EvaluationCriteria("clarity", "How clear and understandable is the text?", 0.3),
                    EvaluationCriteria("accuracy", "How accurate and correct is the information?", 0.3),
                    EvaluationCriteria("completeness", "How complete and thorough is the response?", 0.2),
                    EvaluationCriteria("relevance", "How relevant is the content to the task?", 0.2)
                ]

            # Format criteria for prompt
            criteria_text = "\n".join([
                f"- {c.name}: {c.description} (weight: {c.weight})"
                for c in criteria
            ])

            # Generate prompt
            prompt = self.EVALUATION_PROMPT.format(
                text=text,
                criteria=criteria_text
            )

            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            eval_data = self._parse_evaluation_response(response)

            # Update criteria with scores
            for criterion in criteria:
                for score_data in eval_data.get("criteria_scores", []):
                    if score_data.get("name", "").lower() == criterion.name.lower():
                        criterion.score = score_data.get("score", 0.5)
                        criterion.reasoning = score_data.get("reasoning", "")
                        break
                else:
                    # Default if not found
                    criterion.score = 0.5
                    criterion.reasoning = "Not evaluated"

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return EvaluationResult(
                overall_score=eval_data.get("overall_score", 0.5),
                criteria_scores=criteria,
                strengths=eval_data.get("strengths", []),
                weaknesses=eval_data.get("weaknesses", []),
                suggestions=eval_data.get("suggestions", []),
                confidence=eval_data.get("confidence", 0.5),
                evaluation_type=evaluation_type,
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost
            )

        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            # Return a default result on error
            return EvaluationResult(
                overall_score=0.0,
                criteria_scores=criteria or [],
                strengths=[],
                weaknesses=[f"Evaluation failed: {str(e)}"],
                suggestions=[],
                confidence=0.0,
                evaluation_type=evaluation_type,
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0
            )

    async def compare(
        self,
        response_a: str,
        response_b: str,
        criteria: Optional[List[EvaluationCriteria]] = None
    ) -> EvaluationResult:
        """
        Compare two responses and determine which is better.

        Args:
            response_a: First response to compare
            response_b: Second response to compare
            criteria: Comparison criteria

        Returns:
            Evaluation result with comparison details
        """
        try:
            # Use default comparison criteria if none provided
            if criteria is None:
                criteria = [
                    EvaluationCriteria("quality", "Overall response quality", 0.4),
                    EvaluationCriteria("accuracy", "Factual accuracy", 0.3),
                    EvaluationCriteria("relevance", "Relevance to the task", 0.3)
                ]

            # Format criteria
            criteria_text = "\n".join([
                f"- {c.name}: {c.description}"
                for c in criteria
            ])

            # Generate comparison prompt
            prompt = self.COMPARISON_PROMPT.format(
                response_a=response_a,
                response_b=response_b,
                criteria=criteria_text
            )

            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            eval_data = self._parse_evaluation_response(response)

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return EvaluationResult(
                overall_score=eval_data.get("overall_score", 0.5),
                criteria_scores=criteria,
                strengths=eval_data.get("strengths", []),
                weaknesses=eval_data.get("weaknesses", []),
                suggestions=eval_data.get("suggestions", []),
                confidence=eval_data.get("confidence", 0.5),
                evaluation_type="comparison",
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost
            )

        except Exception as e:
            logger.error(f"Comparison failed: {e}")
            return EvaluationResult(
                overall_score=0.5,  # Tie on error
                criteria_scores=criteria or [],
                strengths=[],
                weaknesses=[f"Comparison failed: {str(e)}"],
                suggestions=[],
                confidence=0.0,
                evaluation_type="comparison",
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0
            )

    async def evaluate_batch(
        self,
        texts: List[str],
        criteria: Optional[List[EvaluationCriteria]] = None,
        max_concurrent: int = 5
    ) -> List[EvaluationResult]:
        """
        Evaluate multiple texts concurrently.

        Args:
            texts: List of texts to evaluate
            criteria: Evaluation criteria
            max_concurrent: Maximum concurrent API calls

        Returns:
            List of evaluation results
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def evaluate_with_limit(text: str) -> EvaluationResult:
            async with semaphore:
                return await self.evaluate(text, criteria)

        tasks = [evaluate_with_limit(text) for text in texts]
        return await asyncio.gather(*tasks)


# Example usage
async def main():
    """Example usage of the baseline evaluation engine."""
    import os
    api_key = os.getenv("TOGETHER_API_KEY", "")

    if not api_key:
        print("Please set TOGETHER_API_KEY environment variable")
        return

    evaluator = BaselineEvaluationEngine(api_key=api_key)

    # Example text to evaluate
    sample_text = """
    Machine learning is a subset of artificial intelligence that enables
    computers to learn from data without being explicitly programmed.
    It uses algorithms to identify patterns and make decisions.
    """

    # Evaluate the text
    result = await evaluator.evaluate(sample_text)

    print(f"Overall Score: {result.overall_score:.2f}")
    print(f"Strengths: {', '.join(result.strengths)}")
    print(f"Weaknesses: {', '.join(result.weaknesses)}")
    print(f"Suggestions: {', '.join(result.suggestions)}")
    print(f"Cost: ${result.cost_usd:.4f}")


if __name__ == "__main__":
    asyncio.run(main())