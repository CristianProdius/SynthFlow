"""
DSPy Instruction Generation Program using InstructionSignature.

This module implements instruction-following dataset generation using DSPy's
Predict module with support for diverse task types and output formats.
"""

import os
import json
import random
import time
import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import dspy
from dspy import Predict, ChainOfThought, Module

# Import our signatures
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from backend.dspy_modules.signatures.instruction import (
    InstructionSignature,
    BatchInstructionSignature,
    ChainedInstructionSignature,
    SpecializedInstructionSignature,
    InstructionExample,
    InstructionDataset
)

logger = logging.getLogger(__name__)


# Task type configurations for diversity
TASK_TYPES = {
    "summarization": {
        "description": "Summarize text into concise key points",
        "domains": ["news", "academic", "technical", "business"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "translation": {
        "description": "Translate text between languages",
        "domains": ["general", "technical", "literary", "conversational"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "code_generation": {
        "description": "Generate code to solve programming problems",
        "domains": ["algorithms", "web", "data_science", "systems"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "math_problem": {
        "description": "Solve mathematical problems step by step",
        "domains": ["arithmetic", "algebra", "calculus", "statistics"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "creative_writing": {
        "description": "Generate creative text content",
        "domains": ["fiction", "poetry", "scripts", "essays"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": False
    },
    "classification": {
        "description": "Classify text into categories",
        "domains": ["sentiment", "topic", "intent", "emotion"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "extraction": {
        "description": "Extract specific information from text",
        "domains": ["entities", "facts", "relationships", "metadata"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "question_answering": {
        "description": "Answer questions based on context",
        "domains": ["factual", "inferential", "analytical", "comparative"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "reasoning": {
        "description": "Solve problems requiring logical reasoning",
        "domains": ["logical", "causal", "analytical", "critical"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    },
    "editing": {
        "description": "Edit and improve existing text",
        "domains": ["grammar", "style", "clarity", "tone"],
        "complexities": ["simple", "intermediate", "advanced"],
        "input_required": True
    }
}


@dataclass
class InstructionProgramOutput:
    """Structured output for instruction generation."""
    examples: List[Dict[str, Any]]
    total_examples: int
    task_distribution: Dict[str, int]
    difficulty_distribution: Dict[str, int]
    domain_distribution: Dict[str, int]
    diversity_score: float
    latency_ms: float
    tokens_used: int
    cost_usd: float
    model_used: str
    dspy_method: str
    formats_available: List[str]
    format_type: str = "alpaca"  # Default format type


class InstructionProgram(Module):
    """
    DSPy program for instruction-following dataset generation.

    This program generates diverse instruction examples across different
    task types, domains, and complexity levels.
    """

    def __init__(
        self,
        use_chain_of_thought: bool = False,
        use_specialized: bool = False,
        model: Optional[str] = None,
        temperature: float = 0.8,  # Higher for diversity
        max_tokens: int = 2000,
        ensure_diversity: bool = True
    ):
        """
        Initialize the instruction generation program.

        Args:
            use_chain_of_thought: Whether to use ChainOfThought
            use_specialized: Whether to use SpecializedInstructionSignature
            model: Model name (if None, uses configured default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            ensure_diversity: Whether to enforce diversity in generation
        """
        super().__init__()

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_chain_of_thought = use_chain_of_thought
        self.ensure_diversity = ensure_diversity

        # Select signature
        if use_specialized:
            signature = SpecializedInstructionSignature
            self.signature_type = "SpecializedInstructionSignature"
        else:
            signature = InstructionSignature
            self.signature_type = "InstructionSignature"

        # Initialize DSPy module
        if use_chain_of_thought:
            self.predictor = ChainOfThought(signature)
            self.dspy_method = "ChainOfThought"
        else:
            self.predictor = Predict(signature)
            self.dspy_method = "Predict"

        # Track usage
        self.last_usage = {}

        # Track generated examples for diversity
        self.generated_cache = defaultdict(list)

    def forward(
        self,
        task_type: str,
        domain: Optional[str] = None,
        complexity_level: Optional[str] = None
    ) -> dspy.Prediction:
        """
        Forward pass through the instruction predictor.

        Args:
            task_type: Type of instruction task
            domain: Optional domain context
            complexity_level: Optional complexity level

        Returns:
            dspy.Prediction with instruction generation results
        """
        # Build inputs
        inputs = {"task_type": task_type}

        if domain:
            inputs["domain"] = domain
        if complexity_level:
            inputs["complexity_level"] = complexity_level

        # Call predictor
        prediction = self.predictor(**inputs)

        # Store usage if available
        if hasattr(prediction, '_usage'):
            self.last_usage = prediction._usage

        return prediction

    def _select_diverse_parameters(
        self,
        task_type: str,
        num_examples: int
    ) -> List[Tuple[str, str, str]]:
        """
        Select diverse parameters for generating multiple examples.

        Args:
            task_type: Base task type
            num_examples: Number of examples to generate

        Returns:
            List of (task_type, domain, complexity) tuples
        """
        parameters = []

        # Get task configuration
        task_config = TASK_TYPES.get(task_type, TASK_TYPES["reasoning"])

        domains = task_config["domains"]
        complexities = task_config["complexities"]

        # Generate diverse combinations
        for i in range(num_examples):
            # Rotate through domains and complexities for diversity
            domain = domains[i % len(domains)]
            complexity = complexities[i % len(complexities)]

            # Add some randomization
            if self.ensure_diversity and i > 0 and random.random() > 0.5:
                domain = random.choice(domains)
                complexity = random.choice(complexities)

            parameters.append((task_type, domain, complexity))

        return parameters

    def _parse_instruction_output(
        self,
        prediction: dspy.Prediction,
        task_type: str
    ) -> InstructionExample:
        """
        Parse prediction output into InstructionExample.

        Args:
            prediction: DSPy prediction
            task_type: Task type for the instruction

        Returns:
            InstructionExample object
        """
        instruction = getattr(prediction, 'instruction', '')
        input_text = getattr(prediction, 'input', None)
        output = getattr(prediction, 'output', '')

        # Clean up input field
        if input_text and isinstance(input_text, str):
            if input_text.lower() in ['none', 'null', 'n/a', '']:
                input_text = None

        # Determine difficulty if not provided
        difficulty = "medium"
        if hasattr(prediction, 'difficulty'):
            difficulty = getattr(prediction, 'difficulty', 'medium')
        else:
            # Estimate based on output length
            if len(output) < 100:
                difficulty = "easy"
            elif len(output) > 500:
                difficulty = "hard"

        # Extract domain if available and add to metadata
        metadata = {"generated_by": "DSPy"}
        if hasattr(prediction, 'domain'):
            domain = getattr(prediction, 'domain')
            metadata['domain'] = domain

        return InstructionExample(
            instruction=instruction,
            input=input_text,
            output=output,
            task_type=task_type,
            difficulty=difficulty,
            metadata=metadata
        )

    def _calculate_diversity_score(
        self,
        examples: List[InstructionExample]
    ) -> float:
        """
        Calculate diversity score for generated examples.

        Args:
            examples: List of instruction examples

        Returns:
            Diversity score (0.0 to 1.0)
        """
        if len(examples) <= 1:
            return 0.0

        diversity_factors = {
            "task_types": set(),
            "difficulties": set(),
            "domains": set(),
            "instruction_starts": set(),
            "output_lengths": []
        }

        for ex in examples:
            diversity_factors["task_types"].add(ex.task_type)
            diversity_factors["difficulties"].add(ex.difficulty)
            domain = ex.metadata.get('domain')
            if domain:
                diversity_factors["domains"].add(domain)

            # Check instruction diversity
            instruction_start = ex.instruction.split()[:3]
            diversity_factors["instruction_starts"].add(" ".join(instruction_start))

            # Track output length diversity
            diversity_factors["output_lengths"].append(len(ex.output))

        # Calculate scores
        scores = []

        # Task type diversity
        task_diversity = len(diversity_factors["task_types"]) / max(3, len(examples) / 3)
        scores.append(min(1.0, task_diversity))

        # Difficulty diversity
        diff_diversity = len(diversity_factors["difficulties"]) / 3
        scores.append(diff_diversity)

        # Domain diversity
        if diversity_factors["domains"]:
            domain_diversity = len(diversity_factors["domains"]) / max(3, len(examples) / 2)
            scores.append(min(1.0, domain_diversity))

        # Instruction diversity
        inst_diversity = len(diversity_factors["instruction_starts"]) / len(examples)
        scores.append(inst_diversity)

        # Output length variance
        if diversity_factors["output_lengths"]:
            lengths = diversity_factors["output_lengths"]
            avg_length = sum(lengths) / len(lengths)
            variance = sum((l - avg_length) ** 2 for l in lengths) / len(lengths)
            length_diversity = min(1.0, variance / (avg_length ** 2) if avg_length > 0 else 0)
            scores.append(length_diversity)

        return sum(scores) / len(scores)

    def run(
        self,
        task_type: str,
        domain: Optional[str] = None,
        complexity_level: Optional[str] = None,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Run instruction generation for a single example.

        Args:
            task_type: Type of instruction task
            domain: Optional domain context
            complexity_level: Optional complexity level
            return_structured: Whether to return structured output

        Returns:
            Structured instruction generation results
        """
        start_time = time.time()

        try:
            # If diversity is enabled and no specific params, randomize
            if self.ensure_diversity:
                if not domain and task_type in TASK_TYPES:
                    domain = random.choice(TASK_TYPES[task_type]["domains"])
                if not complexity_level and task_type in TASK_TYPES:
                    complexity_level = random.choice(TASK_TYPES[task_type]["complexities"])

            # Run prediction - call predictor directly to avoid forward() warning
            inputs = {"task_type": task_type}
            if domain:
                inputs["domain"] = domain
            if complexity_level:
                inputs["complexity_level"] = complexity_level
            prediction = self.predictor(**inputs)

            # Parse example
            example = self._parse_instruction_output(prediction, task_type)

            # Create distributions
            task_dist = {task_type: 1}
            diff_dist = {example.difficulty: 1}
            domain = example.metadata.get('domain')
            domain_dist = {domain: 1} if domain else {}

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            tokens_used = self.last_usage.get('total_tokens', 500)
            cost_usd = self._calculate_cost(tokens_used)

            # Create output
            output = InstructionProgramOutput(
                examples=[asdict(example)],
                total_examples=1,
                task_distribution=task_dist,
                difficulty_distribution=diff_dist,
                domain_distribution=domain_dist,
                diversity_score=0.0,  # Single example has no diversity
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                model_used=self.model or "default",
                dspy_method=self.dspy_method,
                formats_available=["alpaca", "sharegpt"],
                format_type="alpaca"
            )

            if return_structured:
                return asdict(output)
            else:
                return output

        except Exception as e:
            logger.error(f"Instruction generation failed: {e}")
            return {
                "examples": [],
                "total_examples": 0,
                "task_distribution": {},
                "difficulty_distribution": {},
                "domain_distribution": {},
                "diversity_score": 0.0,
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": 0,
                "cost_usd": 0.0,
                "model_used": self.model or "default",
                "dspy_method": self.dspy_method,
                "formats_available": [],
                "format_type": "alpaca",
                "error": str(e)
            }

    def batch_run(
        self,
        task_types: List[str],
        num_per_type: int = 2,
        ensure_diversity: bool = True,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Generate multiple instruction examples with diversity.

        Args:
            task_types: List of task types to generate
            num_per_type: Number of examples per task type
            ensure_diversity: Whether to ensure diversity
            return_structured: Whether to return structured output

        Returns:
            Structured results with multiple diverse examples
        """
        start_time = time.time()
        all_examples = []
        task_dist = defaultdict(int)
        diff_dist = defaultdict(int)
        domain_dist = defaultdict(int)
        total_tokens = 0
        total_cost = 0.0

        try:
            for task_type in task_types:
                # Select diverse parameters
                if ensure_diversity:
                    parameters = self._select_diverse_parameters(task_type, num_per_type)
                else:
                    parameters = [(task_type, None, None)] * num_per_type

                # Generate examples
                for task, domain, complexity in parameters:
                    # Call predictor directly to avoid forward() warning
                    inputs = {"task_type": task}
                    if domain:
                        inputs["domain"] = domain
                    if complexity:
                        inputs["complexity_level"] = complexity
                    prediction = self.predictor(**inputs)
                    example = self._parse_instruction_output(prediction, task)

                    all_examples.append(example)

                    # Update distributions
                    task_dist[example.task_type] += 1
                    diff_dist[example.difficulty] += 1
                    domain = example.metadata.get('domain')
                    if domain:
                        domain_dist[domain] += 1

                    # Track usage
                    tokens = self.last_usage.get('total_tokens', 500)
                    total_tokens += tokens
                    total_cost += self._calculate_cost(tokens)

            # Calculate diversity score
            diversity_score = self._calculate_diversity_score(all_examples)

            # Convert examples to dicts
            example_dicts = [asdict(ex) for ex in all_examples]

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000

            # Create output
            output = InstructionProgramOutput(
                examples=example_dicts,
                total_examples=len(all_examples),
                task_distribution=dict(task_dist),
                difficulty_distribution=dict(diff_dist),
                domain_distribution=dict(domain_dist),
                diversity_score=diversity_score,
                latency_ms=latency_ms,
                tokens_used=total_tokens,
                cost_usd=total_cost,
                model_used=self.model or "default",
                dspy_method=self.dspy_method,
                formats_available=["alpaca", "sharegpt"],
                format_type="alpaca"
            )

            if return_structured:
                return asdict(output)
            else:
                return output

        except Exception as e:
            logger.error(f"Batch instruction generation failed: {e}")
            return {
                "examples": [],
                "total_examples": 0,
                "task_distribution": {},
                "difficulty_distribution": {},
                "domain_distribution": {},
                "diversity_score": 0.0,
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": total_tokens,
                "cost_usd": total_cost,
                "model_used": self.model or "default",
                "dspy_method": self.dspy_method,
                "formats_available": [],
                "format_type": "alpaca",
                "error": str(e)
            }

    def export_dataset(
        self,
        examples: List[Dict[str, Any]],
        format_type: str = "alpaca"
    ) -> List[Dict[str, Any]]:
        """
        Export examples in specific format.

        Args:
            examples: List of instruction examples
            format_type: Format type (alpaca, sharegpt)

        Returns:
            Formatted dataset
        """
        formatted = []

        for ex_dict in examples:
            # Convert dict back to InstructionExample if needed
            if not isinstance(ex_dict, InstructionExample):
                example = InstructionExample(**ex_dict)
            else:
                example = ex_dict

            if format_type == "alpaca":
                formatted.append(example.to_alpaca_format())
            elif format_type == "sharegpt":
                formatted.append(example.to_sharegpt_format())
            else:
                formatted.append(asdict(example))

        return formatted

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


class ConfiguredInstructionProgram:
    """
    Factory class for creating configured instruction programs with Together.ai.
    """

    @staticmethod
    def create_with_together(
        api_key: Optional[str] = None,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.8,
        max_tokens: int = 2000,
        use_chain_of_thought: bool = False,
        ensure_diversity: bool = True
    ) -> InstructionProgram:
        """
        Create an instruction program configured with Together.ai.

        Args:
            api_key: Together.ai API key
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            use_chain_of_thought: Whether to use ChainOfThought
            ensure_diversity: Whether to ensure diversity

        Returns:
            Configured InstructionProgram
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
        return InstructionProgram(
            use_chain_of_thought=use_chain_of_thought,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            ensure_diversity=ensure_diversity
        )


# Example usage and testing
def main():
    """Example usage of the instruction program."""
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 60)
    print("DSPy Instruction Generation Program")
    print("=" * 60)

    # Create program with Together.ai
    program = ConfiguredInstructionProgram.create_with_together(
        use_chain_of_thought=False,
        ensure_diversity=True
    )

    # Test 1: Single instruction generation
    print("\n1. Single Instruction Generation")
    print("-" * 40)

    result = program.run(
        task_type="code_generation",
        domain="algorithms",
        complexity_level="intermediate"
    )

    if result['examples']:
        ex = result['examples'][0]
        print(f"Task: {ex['task_type']}")
        print(f"Instruction: {ex['instruction'][:100]}...")
        print(f"Input: {'Yes' if ex['input'] else 'No'}")
        print(f"Output: {ex['output'][:100]}...")
        print(f"Difficulty: {ex['difficulty']}")
        print(f"Domain: {ex.get('domain', 'N/A')}")

    print(f"\nMethod: {result['dspy_method']}")
    print(f"Latency: {result['latency_ms']:.2f}ms")
    print(f"Cost: ${result['cost_usd']:.6f}")

    # Test 2: Batch generation with diversity
    print("\n2. Batch Generation with Diversity")
    print("-" * 40)

    batch_result = program.batch_run(
        task_types=["summarization", "translation", "math_problem"],
        num_per_type=2,
        ensure_diversity=True
    )

    print(f"Generated {batch_result['total_examples']} examples")
    print(f"Task distribution: {batch_result['task_distribution']}")
    print(f"Difficulty distribution: {batch_result['difficulty_distribution']}")
    print(f"Diversity score: {batch_result['diversity_score']:.2f}")

    # Show a few examples
    for i, ex in enumerate(batch_result['examples'][:3], 1):
        print(f"\nExample {i}:")
        print(f"  Type: {ex['task_type']}")
        print(f"  Instruction: {ex['instruction'][:80]}...")

    # Test 3: Export formats
    print("\n3. Export Formats")
    print("-" * 40)

    if batch_result['examples']:
        # Export as Alpaca format
        alpaca_data = program.export_dataset(
            batch_result['examples'][:2],
            format_type="alpaca"
        )
        print("\nAlpaca format:")
        print(json.dumps(alpaca_data[0], indent=2)[:300] + "...")

        # Export as ShareGPT format
        sharegpt_data = program.export_dataset(
            batch_result['examples'][:1],
            format_type="sharegpt"
        )
        print("\nShareGPT format:")
        print(json.dumps(sharegpt_data[0], indent=2)[:300] + "...")

    print(f"\nTotal cost: ${batch_result['cost_usd']:.6f}")


if __name__ == "__main__":
    main()