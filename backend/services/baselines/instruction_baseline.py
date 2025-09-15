"""
Baseline instruction generation using direct Together.ai API calls.

This module implements instruction-following dataset generation using
traditional prompt engineering without DSPy framework, for comparison purposes.
"""

import json
import re
import time
import random
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import asyncio
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
import logging

logger = logging.getLogger(__name__)


@dataclass
class InstructionExample:
    """Single instruction-following example."""
    instruction: str
    input: Optional[str]  # Optional context/input for the instruction
    output: str
    task_type: str
    difficulty: str = "medium"  # easy, medium, hard
    domain: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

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


@dataclass
class InstructionGenerationResult:
    """Result of instruction generation."""
    examples: List[InstructionExample]
    total_examples: int
    task_distribution: Dict[str, int]
    difficulty_distribution: Dict[str, int]
    raw_response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    parsing_errors: List[str] = field(default_factory=list)
    format_type: str = "alpaca"  # Default format type


class BaselineInstructionGenerator:
    """
    Baseline instruction generator using traditional prompt engineering.

    This implementation uses carefully crafted prompts to generate diverse
    instruction-following examples without DSPy's automatic optimization.
    """

    # Task-specific prompt templates
    TASK_TEMPLATES = {
        "summarization": """Generate an instruction-following example for text summarization.

Create a realistic example with:
1. A clear summarization instruction
2. Input text to summarize (100-300 words)
3. A concise, accurate summary

Format as JSON:
{{
  "instruction": "Summarize the following text in 2-3 sentences",
  "input": "[text to summarize]",
  "output": "[summary]",
  "difficulty": "easy|medium|hard"
}}""",

        "translation": """Generate an instruction-following example for language translation.

Create a realistic example with:
1. A translation instruction specifying source and target languages
2. Input text in the source language
3. Accurate translation in the target language

Format as JSON:
{{
  "instruction": "Translate the following from [source] to [target]",
  "input": "[source language text]",
  "output": "[translated text]",
  "difficulty": "easy|medium|hard"
}}""",

        "code_generation": """Generate an instruction-following example for code generation.

Create a realistic programming task with:
1. A clear coding instruction
2. Optional input specifications or constraints
3. Working code solution with comments

Format as JSON:
{{
  "instruction": "Write a function that [specific task]",
  "input": "[optional specifications]",
  "output": "[code solution]",
  "difficulty": "easy|medium|hard"
}}""",

        "math_problem": """Generate an instruction-following example for mathematical problem solving.

Create a math problem with:
1. A clear mathematical question
2. Optional given information
3. Step-by-step solution with final answer

Format as JSON:
{{
  "instruction": "Solve the following math problem",
  "input": "[problem statement]",
  "output": "[solution with steps]",
  "difficulty": "easy|medium|hard"
}}""",

        "creative_writing": """Generate an instruction-following example for creative writing.

Create a creative writing task with:
1. A specific writing prompt
2. Optional constraints or themes
3. A creative response

Format as JSON:
{{
  "instruction": "Write a [type of creative content]",
  "input": "[optional context or constraints]",
  "output": "[creative text]",
  "difficulty": "easy|medium|hard"
}}""",

        "classification": """Generate an instruction-following example for text classification.

Create a classification task with:
1. Classification instruction with categories
2. Text to classify
3. Correct classification with reasoning

Format as JSON:
{{
  "instruction": "Classify the following text into one of these categories: [list]",
  "input": "[text to classify]",
  "output": "[category and explanation]",
  "difficulty": "easy|medium|hard"
}}""",

        "extraction": """Generate an instruction-following example for information extraction.

Create an extraction task with:
1. Clear extraction instruction
2. Source text containing information
3. Extracted information in specified format

Format as JSON:
{{
  "instruction": "Extract [specific information] from the text",
  "input": "[source text]",
  "output": "[extracted information]",
  "difficulty": "easy|medium|hard"
}}""",

        "question_answering": """Generate an instruction-following example for question answering.

Create a Q&A example with:
1. A specific question
2. Context containing the answer
3. Accurate answer based on context

Format as JSON:
{{
  "instruction": "Answer the question based on the context",
  "input": "Context: [context]\\nQuestion: [question]",
  "output": "[answer]",
  "difficulty": "easy|medium|hard"
}}""",

        "reasoning": """Generate an instruction-following example for logical reasoning.

Create a reasoning task with:
1. A reasoning problem or puzzle
2. Optional constraints or rules
3. Step-by-step logical solution

Format as JSON:
{{
  "instruction": "Solve this reasoning problem",
  "input": "[problem description]",
  "output": "[reasoned solution]",
  "difficulty": "easy|medium|hard"
}}""",

        "editing": """Generate an instruction-following example for text editing.

Create an editing task with:
1. Specific editing instruction
2. Text to be edited
3. Properly edited text

Format as JSON:
{{
  "instruction": "Edit the following text to [specific improvement]",
  "input": "[original text]",
  "output": "[edited text]",
  "difficulty": "easy|medium|hard"
}}"""
    }

    # General multi-example prompt template
    BATCH_PROMPT_TEMPLATE = """Generate {num_examples} diverse instruction-following training examples for the task type: {task_type}

Requirements:
1. Each example should be unique and realistic
2. Vary the difficulty (easy, medium, hard)
3. Include clear instructions, optional inputs, and accurate outputs
4. {domain_context}
5. Focus on {complexity_focus}

Return as a JSON array where each example has:
- instruction: Clear task instruction
- input: Optional context or data (can be null or empty string)
- output: Expected response
- difficulty: easy|medium|hard

Examples should demonstrate different aspects of {task_type}."""

    # Domain-specific contexts
    DOMAIN_CONTEXTS = {
        "medical": "Use medical terminology and healthcare scenarios",
        "legal": "Include legal concepts and formal language",
        "technical": "Focus on technical documentation and specifications",
        "academic": "Use scholarly language and academic topics",
        "business": "Include business scenarios and professional communication",
        "general": "Cover everyday topics accessible to general audience"
    }

    def __init__(
        self,
        api_key: str,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.8,  # Higher for more diversity
        max_tokens: int = 2000,
        api_base: str = "https://api.together.xyz/v1"
    ):
        """
        Initialize the baseline instruction generator.

        Args:
            api_key: Together.ai API key
            model: Model to use for generation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            api_base: Together.ai API base URL
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base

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

    def _parse_json_response(
        self,
        response: str,
        task_type: str
    ) -> Tuple[List[InstructionExample], List[str]]:
        """
        Parse JSON response into instruction examples.

        Args:
            response: Raw LLM response
            task_type: Type of task for the examples

        Returns:
            Tuple of (list of examples, list of errors)
        """
        examples = []
        errors = []

        try:
            # Extract JSON from response
            json_match = re.search(r'(\[.*\]|\{.*\})', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = response

            data = json.loads(json_str)

            # Handle both single object and array
            if isinstance(data, dict):
                data = [data]
            elif not isinstance(data, list):
                errors.append("Response is not a JSON array or object")
                return examples, errors

            # Parse each example
            for i, item in enumerate(data):
                try:
                    example = InstructionExample(
                        instruction=item.get("instruction", ""),
                        input=item.get("input") if item.get("input") else None,
                        output=item.get("output", ""),
                        task_type=task_type,
                        difficulty=item.get("difficulty", "medium"),
                        domain=item.get("domain"),
                        metadata=item.get("metadata", {})
                    )

                    # Validate example
                    if example.instruction and example.output:
                        examples.append(example)
                    else:
                        errors.append(f"Example {i+1} missing instruction or output")

                except (KeyError, ValueError) as e:
                    errors.append(f"Error parsing example {i+1}: {str(e)}")

        except json.JSONDecodeError as e:
            errors.append(f"JSON parsing failed: {str(e)}")
            # Try to extract examples manually
            examples, manual_errors = self._parse_text_response(response, task_type)
            errors.extend(manual_errors)

        return examples, errors

    def _parse_text_response(
        self,
        response: str,
        task_type: str
    ) -> Tuple[List[InstructionExample], List[str]]:
        """
        Parse text response as fallback.

        Args:
            response: Raw LLM response
            task_type: Type of task

        Returns:
            Tuple of (list of examples, list of errors)
        """
        examples = []
        errors = []

        # Pattern for instruction-input-output format
        pattern = re.compile(
            r'(?:Instruction|INSTRUCTION):\s*(.+?)\n'
            r'(?:Input|INPUT):\s*(.+?)\n'
            r'(?:Output|OUTPUT):\s*(.+?)(?=\n(?:Instruction|INSTRUCTION):|$)',
            re.IGNORECASE | re.DOTALL
        )

        matches = pattern.findall(response)

        for instruction, input_text, output in matches:
            examples.append(InstructionExample(
                instruction=instruction.strip(),
                input=input_text.strip() if input_text.strip() else None,
                output=output.strip(),
                task_type=task_type,
                difficulty="medium"
            ))

        if not examples:
            errors.append("No instruction examples could be extracted")

        return examples, errors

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

    async def generate_single(
        self,
        task_type: str,
        domain: Optional[str] = None,
        complexity_level: Optional[str] = "intermediate"
    ) -> InstructionGenerationResult:
        """
        Generate a single instruction example.

        Args:
            task_type: Type of instruction task
            domain: Optional domain context
            complexity_level: Complexity level

        Returns:
            InstructionGenerationResult with example
        """
        # Select template
        if task_type.lower() in self.TASK_TEMPLATES:
            prompt = self.TASK_TEMPLATES[task_type.lower()]
        else:
            # Use generic template
            domain_context = self.DOMAIN_CONTEXTS.get(domain, "")
            prompt = f"""Generate an instruction-following example for {task_type}.

Domain: {domain or 'general'}
Complexity: {complexity_level}
{domain_context}

Return as JSON with instruction, input (optional), output, and difficulty."""

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            examples, errors = self._parse_json_response(response, task_type)

            # Calculate metrics
            task_dist = {task_type: len(examples)}
            diff_dist = {}
            for ex in examples:
                diff_dist[ex.difficulty] = diff_dist.get(ex.difficulty, 0) + 1

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return InstructionGenerationResult(
                examples=examples,
                total_examples=len(examples),
                task_distribution=task_dist,
                difficulty_distribution=diff_dist,
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost,
                parsing_errors=errors
            )

        except Exception as e:
            logger.error(f"Instruction generation failed: {e}")
            return InstructionGenerationResult(
                examples=[],
                total_examples=0,
                task_distribution={},
                difficulty_distribution={},
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0,
                parsing_errors=[str(e)]
            )

    async def generate_batch(
        self,
        task_type: str,
        num_examples: int = 5,
        domain: Optional[str] = None,
        diversity_focus: str = "difficulty"
    ) -> InstructionGenerationResult:
        """
        Generate multiple instruction examples.

        Args:
            task_type: Type of instruction task
            num_examples: Number of examples to generate
            domain: Optional domain context
            diversity_focus: What to vary (difficulty, format, length)

        Returns:
            InstructionGenerationResult with multiple examples
        """
        # Build prompt
        domain_context = self.DOMAIN_CONTEXTS.get(domain, "Use general topics")

        complexity_focus = {
            "difficulty": "varying difficulty levels from simple to complex",
            "format": "different input/output formats and structures",
            "length": "varying lengths from concise to detailed",
            "domain": "different subject areas and contexts"
        }.get(diversity_focus, "diverse examples")

        prompt = self.BATCH_PROMPT_TEMPLATE.format(
            num_examples=num_examples,
            task_type=task_type,
            domain_context=domain_context,
            complexity_focus=complexity_focus
        )

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            examples, errors = self._parse_json_response(response, task_type)

            # Calculate distributions
            task_dist = {}
            diff_dist = {}
            for ex in examples:
                task_dist[ex.task_type] = task_dist.get(ex.task_type, 0) + 1
                diff_dist[ex.difficulty] = diff_dist.get(ex.difficulty, 0) + 1

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return InstructionGenerationResult(
                examples=examples,
                total_examples=len(examples),
                task_distribution=task_dist,
                difficulty_distribution=diff_dist,
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost,
                parsing_errors=errors
            )

        except Exception as e:
            logger.error(f"Batch instruction generation failed: {e}")
            return InstructionGenerationResult(
                examples=[],
                total_examples=0,
                task_distribution={},
                difficulty_distribution={},
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0,
                parsing_errors=[str(e)]
            )

    async def generate_diverse_dataset(
        self,
        task_types: List[str],
        examples_per_task: int = 3,
        max_concurrent: int = 3
    ) -> List[InstructionGenerationResult]:
        """
        Generate a diverse dataset across multiple task types.

        Args:
            task_types: List of task types to generate
            examples_per_task: Examples per task type
            max_concurrent: Maximum concurrent API calls

        Returns:
            List of InstructionGenerationResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def generate_for_task(task: str) -> InstructionGenerationResult:
            async with semaphore:
                # Randomly select domain for diversity
                domain = random.choice(["general", "technical", "academic", "business"])
                return await self.generate_batch(
                    task_type=task,
                    num_examples=examples_per_task,
                    domain=domain
                )

        tasks = [generate_for_task(task) for task in task_types]
        return await asyncio.gather(*tasks)


# Example usage and testing
async def main():
    """Example usage of the baseline instruction generator."""
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("TOGETHER_API_KEY")

    if not api_key:
        print("Please set TOGETHER_API_KEY in your .env file")
        return

    # Initialize generator
    generator = BaselineInstructionGenerator(api_key=api_key)

    print("=" * 60)
    print("Baseline Instruction Generation Results")
    print("=" * 60)

    # Test single generation
    print("\n1. Single Instruction Example (Summarization)")
    print("-" * 40)

    result = await generator.generate_single(
        task_type="summarization",
        domain="technical"
    )

    if result.examples:
        example = result.examples[0]
        print(f"Instruction: {example.instruction}")
        print(f"Input: {example.input[:100] if example.input else 'None'}...")
        print(f"Output: {example.output[:100]}...")
        print(f"Difficulty: {example.difficulty}")
        print(f"Cost: ${result.cost_usd:.6f}")

    # Test batch generation
    print("\n2. Batch Generation (Code Generation)")
    print("-" * 40)

    batch_result = await generator.generate_batch(
        task_type="code_generation",
        num_examples=3,
        diversity_focus="difficulty"
    )

    print(f"Generated {batch_result.total_examples} examples")
    print(f"Difficulties: {batch_result.difficulty_distribution}")
    print(f"Total cost: ${batch_result.cost_usd:.6f}")

    for i, ex in enumerate(batch_result.examples[:2], 1):
        print(f"\nExample {i}:")
        print(f"  Instruction: {ex.instruction[:80]}...")
        print(f"  Difficulty: {ex.difficulty}")

    # Test diverse dataset
    print("\n3. Diverse Dataset Generation")
    print("-" * 40)

    task_types = ["summarization", "translation", "math_problem"]
    diverse_results = await generator.generate_diverse_dataset(
        task_types=task_types,
        examples_per_task=2
    )

    total_examples = sum(r.total_examples for r in diverse_results)
    total_cost = sum(r.cost_usd for r in diverse_results)

    print(f"Generated {total_examples} examples across {len(task_types)} task types")
    print(f"Total cost: ${total_cost:.6f}")

    # Show distribution
    all_examples = []
    for result in diverse_results:
        all_examples.extend(result.examples)

    task_counts = {}
    for ex in all_examples:
        task_counts[ex.task_type] = task_counts.get(ex.task_type, 0) + 1

    print(f"Task distribution: {task_counts}")


if __name__ == "__main__":
    asyncio.run(main())