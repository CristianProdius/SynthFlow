"""
Baseline Q&A generation using direct Together.ai API calls.

This module implements question-answer pair generation using manual prompt
engineering without DSPy framework, for comparison purposes.
"""

import json
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import asyncio
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
import logging
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)


@dataclass
class QAPair:
    """Single question-answer pair with metadata."""
    question: str
    answer: str
    relevance_score: float  # 0.0 to 1.0
    difficulty: str = "medium"  # easy, medium, hard
    question_type: str = "factual"  # factual, inferential, conceptual, analytical


@dataclass
class QAGenerationResult:
    """Result of Q&A generation."""
    qa_pairs: List[QAPair]
    total_pairs: int
    average_relevance: float
    context_coverage: float  # Estimated coverage of context
    raw_response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    parsing_errors: List[str] = field(default_factory=list)


class BaselineQAGenerator:
    """
    Baseline Q&A generator using manual prompt engineering.

    This implementation uses carefully crafted prompts and manual parsing
    to generate Q&A pairs without DSPy's automatic optimization.
    """

    # Primary prompt template - structured for JSON output
    PROMPT_TEMPLATE_JSON = """You are an expert educational content creator specializing in generating high-quality question-answer pairs from given text.

Context to analyze:
"{context}"

Task: Generate {num_pairs} diverse question-answer pairs based on the context above.

Requirements:
1. Questions should cover different aspects of the content
2. Answers must be accurate and based solely on the provided context
3. Include a mix of difficulty levels (easy, medium, hard)
4. Use various question types (factual, inferential, conceptual, analytical)
5. Rate the relevance of each Q&A pair to the main topic (0.0 to 1.0)

Return your response as a valid JSON array with this exact structure:
[
  {{
    "question": "Your question here",
    "answer": "Complete answer based on the context",
    "relevance_score": 0.95,
    "difficulty": "medium",
    "question_type": "factual"
  }},
  ...
]

IMPORTANT: Return ONLY the JSON array, no additional text or explanation."""

    # Fallback prompt template - structured text format
    PROMPT_TEMPLATE_TEXT = """Generate {num_pairs} question-answer pairs from this context:

Context: "{context}"

For each Q&A pair, use this exact format:
Q{n}: [question]
A{n}: [answer]
RELEVANCE{n}: [score from 0.0 to 1.0]
DIFFICULTY{n}: [easy/medium/hard]
TYPE{n}: [factual/inferential/conceptual/analytical]

---

Begin generating Q&A pairs now:"""

    # Focused prompt for specific areas
    PROMPT_TEMPLATE_FOCUSED = """Generate {num_pairs} question-answer pairs focusing on {focus_areas} from this context:

Context: "{context}"

Special Instructions:
- Focus primarily on: {focus_areas}
- Ensure questions are relevant to these focus areas
- Provide comprehensive answers

Return as a JSON array with questions, answers, relevance_scores (0-1), difficulty, and question_type."""

    def __init__(
        self,
        api_key: str,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.7,  # Higher for more diverse questions
        max_tokens: int = 1500,  # More tokens for multiple Q&A pairs
        api_base: str = "https://api.together.xyz/v1",
        use_json_format: bool = True
    ):
        """
        Initialize the baseline Q&A generator.

        Args:
            api_key: Together.ai API key
            model: Model to use for generation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            api_base: Together.ai API base URL
            use_json_format: Whether to use JSON-formatted prompt
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base
        self.use_json_format = use_json_format

        # Cost tracking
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

        text = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})

        stats = {
            "latency_ms": latency_ms,
            "tokens_used": usage.get("total_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }

        return text, stats

    def _parse_json_response(self, response: str) -> Tuple[List[QAPair], List[str]]:
        """
        Parse JSON-formatted response.

        Args:
            response: Raw LLM response

        Returns:
            Tuple of (list of QA pairs, list of parsing errors)
        """
        qa_pairs = []
        errors = []

        try:
            # Try to extract JSON array from response
            # Handle potential markdown code blocks
            json_match = re.search(r'(\[.*\])', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = response

            # Parse JSON
            data = json.loads(json_str)

            if not isinstance(data, list):
                errors.append("Response is not a JSON array")
                return qa_pairs, errors

            # Extract Q&A pairs
            for i, item in enumerate(data):
                try:
                    qa_pair = QAPair(
                        question=item.get("question", ""),
                        answer=item.get("answer", ""),
                        relevance_score=float(item.get("relevance_score", 0.5)),
                        difficulty=item.get("difficulty", "medium"),
                        question_type=item.get("question_type", "factual")
                    )

                    # Validate and clean
                    if qa_pair.question and qa_pair.answer:
                        qa_pair.relevance_score = max(0.0, min(1.0, qa_pair.relevance_score))
                        qa_pairs.append(qa_pair)
                    else:
                        errors.append(f"Q&A pair {i+1} missing question or answer")

                except (KeyError, ValueError) as e:
                    errors.append(f"Error parsing Q&A pair {i+1}: {str(e)}")

        except json.JSONDecodeError as e:
            errors.append(f"JSON parsing failed: {str(e)}")
            # Fall back to text parsing
            return self._parse_text_response(response)

        return qa_pairs, errors

    def _parse_text_response(self, response: str) -> Tuple[List[QAPair], List[str]]:
        """
        Parse text-formatted response as fallback.

        Args:
            response: Raw LLM response

        Returns:
            Tuple of (list of QA pairs, list of parsing errors)
        """
        qa_pairs = []
        errors = []

        # Pattern for Q&A pairs in text format
        qa_pattern = re.compile(
            r'Q(\d+):\s*(.+?)\s*A\1:\s*(.+?)(?:RELEVANCE\1:\s*([\d.]+))?'
            r'(?:\s*DIFFICULTY\1:\s*(\w+))?(?:\s*TYPE\1:\s*(\w+))?',
            re.DOTALL | re.IGNORECASE
        )

        matches = qa_pattern.findall(response)

        if not matches:
            # Try simpler pattern
            simple_pattern = re.compile(
                r'(?:Question|Q):\s*(.+?)\s*(?:Answer|A):\s*(.+?)(?=(?:Question|Q):|$)',
                re.DOTALL | re.IGNORECASE
            )
            simple_matches = simple_pattern.findall(response)

            for i, (question, answer) in enumerate(simple_matches):
                qa_pairs.append(QAPair(
                    question=question.strip(),
                    answer=answer.strip(),
                    relevance_score=0.7,  # Default score
                    difficulty="medium",
                    question_type="factual"
                ))
        else:
            for match in matches:
                num, question, answer, relevance, difficulty, qtype = match
                try:
                    relevance_score = float(relevance) if relevance else 0.7
                    relevance_score = max(0.0, min(1.0, relevance_score))
                except ValueError:
                    relevance_score = 0.7

                qa_pairs.append(QAPair(
                    question=question.strip(),
                    answer=answer.strip(),
                    relevance_score=relevance_score,
                    difficulty=difficulty.lower() if difficulty else "medium",
                    question_type=qtype.lower() if qtype else "factual"
                ))

        if not qa_pairs:
            errors.append("No Q&A pairs could be extracted from response")

        return qa_pairs, errors

    def _calculate_relevance_scores(
        self,
        qa_pairs: List[QAPair],
        context: str
    ) -> List[QAPair]:
        """
        Calculate or adjust relevance scores based on context overlap.

        Args:
            qa_pairs: List of Q&A pairs
            context: Original context

        Returns:
            Q&A pairs with adjusted relevance scores
        """
        context_lower = context.lower()
        context_words = set(context_lower.split())

        for qa_pair in qa_pairs:
            # If no relevance score, calculate it
            if qa_pair.relevance_score == 0.0:
                # Check word overlap
                qa_text = f"{qa_pair.question} {qa_pair.answer}".lower()
                qa_words = set(qa_text.split())

                # Calculate Jaccard similarity
                intersection = context_words.intersection(qa_words)
                union = context_words.union(qa_words)
                jaccard = len(intersection) / len(union) if union else 0

                # Check for direct quotes
                answer_in_context = qa_pair.answer.lower() in context_lower

                # Calculate final score
                base_score = jaccard * 0.6
                if answer_in_context:
                    base_score += 0.4

                qa_pair.relevance_score = min(1.0, base_score)

            # Ensure score is in valid range
            qa_pair.relevance_score = max(0.1, min(1.0, qa_pair.relevance_score))

        return qa_pairs

    def _estimate_context_coverage(
        self,
        qa_pairs: List[QAPair],
        context: str
    ) -> float:
        """
        Estimate how well the Q&A pairs cover the context.

        Args:
            qa_pairs: List of Q&A pairs
            context: Original context

        Returns:
            Coverage score from 0.0 to 1.0
        """
        if not qa_pairs:
            return 0.0

        # Split context into sentences
        sentences = re.split(r'[.!?]+', context)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return 0.5

        covered_sentences = set()

        for qa_pair in qa_pairs:
            qa_text = f"{qa_pair.question} {qa_pair.answer}".lower()

            for i, sentence in enumerate(sentences):
                # Check if sentence content is reflected in Q&A
                similarity = SequenceMatcher(
                    None,
                    sentence.lower(),
                    qa_text
                ).ratio()

                if similarity > 0.3:  # Threshold for considering covered
                    covered_sentences.add(i)

        coverage = len(covered_sentences) / len(sentences)
        return min(1.0, coverage)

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

    async def generate(
        self,
        context: str,
        num_pairs: int = 5,
        focus_areas: Optional[str] = None
    ) -> QAGenerationResult:
        """
        Generate Q&A pairs from context.

        Args:
            context: Source text to generate Q&A pairs from
            num_pairs: Number of Q&A pairs to generate
            focus_areas: Optional areas to focus on

        Returns:
            QAGenerationResult with Q&A pairs and metadata
        """
        # Select and format prompt
        if focus_areas and self.use_json_format:
            prompt = self.PROMPT_TEMPLATE_FOCUSED.format(
                context=context,
                num_pairs=num_pairs,
                focus_areas=focus_areas
            )
        elif self.use_json_format:
            prompt = self.PROMPT_TEMPLATE_JSON.format(
                context=context,
                num_pairs=num_pairs
            )
        else:
            prompt = self.PROMPT_TEMPLATE_TEXT.format(
                context=context,
                num_pairs=num_pairs,
                n="{n}"  # Placeholder for numbering
            )

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            if self.use_json_format:
                qa_pairs, errors = self._parse_json_response(response)
            else:
                qa_pairs, errors = self._parse_text_response(response)

            # Calculate/adjust relevance scores
            qa_pairs = self._calculate_relevance_scores(qa_pairs, context)

            # Calculate metrics
            total_pairs = len(qa_pairs)
            average_relevance = (
                sum(qa.relevance_score for qa in qa_pairs) / total_pairs
                if total_pairs > 0 else 0.0
            )
            context_coverage = self._estimate_context_coverage(qa_pairs, context)

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return QAGenerationResult(
                qa_pairs=qa_pairs,
                total_pairs=total_pairs,
                average_relevance=average_relevance,
                context_coverage=context_coverage,
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost,
                parsing_errors=errors
            )

        except Exception as e:
            logger.error(f"Q&A generation failed: {e}")
            return QAGenerationResult(
                qa_pairs=[],
                total_pairs=0,
                average_relevance=0.0,
                context_coverage=0.0,
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0,
                parsing_errors=[f"Generation failed: {str(e)}"]
            )

    async def generate_batch(
        self,
        contexts: List[str],
        num_pairs_each: int = 5,
        max_concurrent: int = 3
    ) -> List[QAGenerationResult]:
        """
        Generate Q&A pairs for multiple contexts.

        Args:
            contexts: List of contexts
            num_pairs_each: Number of pairs per context
            max_concurrent: Maximum concurrent API calls

        Returns:
            List of QAGenerationResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def generate_with_limit(context: str) -> QAGenerationResult:
            async with semaphore:
                return await self.generate(context, num_pairs_each)

        tasks = [generate_with_limit(context) for context in contexts]
        return await asyncio.gather(*tasks)


# Example usage and testing
async def main():
    """Example usage of the baseline Q&A generator."""
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("TOGETHER_API_KEY")

    if not api_key:
        print("Please set TOGETHER_API_KEY in your .env file")
        return

    # Initialize generator
    generator = BaselineQAGenerator(api_key=api_key)

    # Test context
    test_context = """
    Python is a high-level, interpreted programming language known for its
    simplicity and readability. Created by Guido van Rossum and first released
    in 1991, Python emphasizes code readability with its notable use of
    significant whitespace. The language supports multiple programming paradigms,
    including procedural, object-oriented, and functional programming. Python's
    comprehensive standard library and vast ecosystem of third-party packages
    make it suitable for various applications, from web development to data
    science and artificial intelligence.
    """

    print("=" * 60)
    print("Baseline Q&A Generation Results")
    print("=" * 60)

    # Generate Q&A pairs
    result = await generator.generate(test_context, num_pairs=5)

    print(f"\nContext: {test_context[:100]}...")
    print(f"\nGenerated {result.total_pairs} Q&A pairs:")
    print("-" * 40)

    for i, qa in enumerate(result.qa_pairs, 1):
        print(f"\nQ{i}: {qa.question}")
        print(f"A{i}: {qa.answer}")
        print(f"Relevance: {qa.relevance_score:.2f}")
        print(f"Difficulty: {qa.difficulty}")
        print(f"Type: {qa.question_type}")

    print("\n" + "-" * 40)
    print(f"Average Relevance: {result.average_relevance:.2f}")
    print(f"Context Coverage: {result.context_coverage:.2%}")
    print(f"Latency: {result.latency_ms:.2f}ms")
    print(f"Tokens Used: {result.tokens_used}")
    print(f"Cost: ${result.cost_usd:.6f}")

    if result.parsing_errors:
        print(f"\nParsing Errors: {', '.join(result.parsing_errors)}")

    # Test with focus areas
    print("\n" + "=" * 60)
    print("Q&A Generation with Focus Areas")
    print("=" * 60)

    focused_result = await generator.generate(
        test_context,
        num_pairs=3,
        focus_areas="Python's history and creator"
    )

    print(f"\nFocus: Python's history and creator")
    print(f"Generated {focused_result.total_pairs} Q&A pairs")
    for i, qa in enumerate(focused_result.qa_pairs, 1):
        print(f"\nQ{i}: {qa.question}")
        print(f"Relevance: {qa.relevance_score:.2f}")


if __name__ == "__main__":
    asyncio.run(main())