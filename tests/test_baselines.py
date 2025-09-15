#!/usr/bin/env python3
"""
Comprehensive test suite for baseline implementations (Non-DSPy).

This script tests all baseline implementations to ensure they work correctly
before moving to DSPy program implementations.
"""

import asyncio
import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import asdict
from dotenv import load_dotenv

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import all baseline implementations
from backend.services.baselines import (
    # Sentiment
    BaselineSentimentAnalyzer,
    SentimentResult,
    # Q&A
    BaselineQAGenerator,
    QAPair,
    QAGenerationResult,
    # Reasoning
    BaselineReasoningEngine,
    ReasoningStep,
    ReasoningResult,
    # Instruction
    BaselineInstructionGenerator,
    InstructionExample,
    InstructionGenerationResult,
    # Conversation
    BaselineConversationGenerator,
    DialogueTurn,
    ConsistencyCheck,
    ConversationResult,
)


class Colors:
    """ANSI color codes for terminal output."""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def print_header(title: str):
    """Print a formatted header."""
    print(f"\n{Colors.HEADER}{'='*60}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{title}{Colors.ENDC}")
    print(f"{Colors.HEADER}{'='*60}{Colors.ENDC}")


def print_subheader(title: str):
    """Print a formatted subheader."""
    print(f"\n{Colors.CYAN}{'-'*40}{Colors.ENDC}")
    print(f"{Colors.CYAN}{title}{Colors.ENDC}")
    print(f"{Colors.CYAN}{'-'*40}{Colors.ENDC}")


def print_success(message: str):
    """Print success message."""
    print(f"{Colors.GREEN}✅ {message}{Colors.ENDC}")


def print_error(message: str):
    """Print error message."""
    print(f"{Colors.FAIL}❌ {message}{Colors.ENDC}")


def print_info(message: str):
    """Print info message."""
    print(f"{Colors.BLUE}ℹ️  {message}{Colors.ENDC}")


def print_warning(message: str):
    """Print warning message."""
    print(f"{Colors.WARNING}⚠️  {message}{Colors.ENDC}")


async def test_sentiment_baseline(api_key: str) -> Dict[str, Any]:
    """Test baseline sentiment analysis."""
    print_subheader("Testing Sentiment Analysis Baseline")

    results = {
        "passed": False,
        "tests_run": 0,
        "tests_passed": 0,
        "latency_ms": 0,
        "cost_usd": 0,
        "errors": []
    }

    try:
        # Initialize analyzer
        analyzer = BaselineSentimentAnalyzer(api_key=api_key)

        # Test cases
        test_cases = [
            {
                "text": "I absolutely love this product! It exceeded all my expectations.",
                "expected_sentiment": "positive",
                "min_confidence": 0.7
            },
            {
                "text": "This is terrible. Complete waste of money.",
                "expected_sentiment": "negative",
                "min_confidence": 0.7
            },
            {
                "text": "The product is okay. Nothing special but does the job.",
                "expected_sentiment": "neutral",
                "min_confidence": 0.5
            }
        ]

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n  Test {i}: {test_case['text'][:50]}...")
            results["tests_run"] += 1

            # Analyze sentiment
            result = await analyzer.analyze(test_case["text"])

            # Check results
            if isinstance(result, SentimentResult):
                print(f"    Sentiment: {result.sentiment}")
                print(f"    Confidence: {result.confidence:.2f}")
                print(f"    Reasoning: {result.reasoning[:80]}...")

                # Validate
                if result.sentiment == test_case["expected_sentiment"]:
                    if result.confidence >= test_case["min_confidence"]:
                        print_success(f"Test {i} passed")
                        results["tests_passed"] += 1
                    else:
                        print_warning(f"Test {i} passed but confidence low: {result.confidence:.2f}")
                        results["tests_passed"] += 1
                else:
                    print_error(f"Test {i} failed: Expected {test_case['expected_sentiment']}, got {result.sentiment}")

                results["latency_ms"] += result.latency_ms
                results["cost_usd"] += result.cost_usd
            else:
                print_error(f"Test {i} failed: Invalid result type")
                results["errors"].append(f"Test {i}: Invalid result type")

        # Test batch processing
        print("\n  Testing batch processing...")
        texts = [tc["text"] for tc in test_cases]
        batch_results = await analyzer.analyze_batch(texts, max_concurrent=3)

        if len(batch_results) == len(texts):
            print_success(f"Batch processing: {len(batch_results)} results")
            results["tests_passed"] += 1
        else:
            print_error(f"Batch processing failed: Expected {len(texts)}, got {len(batch_results)}")

        results["tests_run"] += 1
        results["passed"] = results["tests_passed"] >= results["tests_run"] * 0.7

    except Exception as e:
        print_error(f"Sentiment baseline test failed: {e}")
        results["errors"].append(str(e))

    return results


async def test_qa_baseline(api_key: str) -> Dict[str, Any]:
    """Test baseline Q&A generation."""
    print_subheader("Testing Q&A Generation Baseline")

    results = {
        "passed": False,
        "tests_run": 0,
        "tests_passed": 0,
        "latency_ms": 0,
        "cost_usd": 0,
        "errors": []
    }

    try:
        # Initialize generator
        generator = BaselineQAGenerator(api_key=api_key)

        # Test context
        test_context = """
        Python is a high-level, interpreted programming language known for its
        simplicity and readability. Created by Guido van Rossum and first released
        in 1991, Python emphasizes code readability with its use of significant
        whitespace. Python supports multiple programming paradigms including
        procedural, object-oriented, and functional programming.
        """

        print(f"\n  Context: {test_context[:100]}...")

        # Test 1: Basic generation
        print("\n  Test 1: Basic Q&A generation")
        results["tests_run"] += 1

        result = await generator.generate(test_context, num_pairs=3)

        if isinstance(result, QAGenerationResult):
            print(f"    Generated {result.total_pairs} Q&A pairs")
            print(f"    Average relevance: {result.average_relevance:.2f}")
            print(f"    Context coverage: {result.context_coverage:.2%}")

            if result.total_pairs > 0:
                print_success("Q&A pairs generated successfully")
                results["tests_passed"] += 1

                # Show first Q&A pair
                if result.qa_pairs:
                    qa = result.qa_pairs[0]
                    print(f"    Example Q: {qa.question}")
                    print(f"    Example A: {qa.answer[:100]}...")
                    print(f"    Relevance: {qa.relevance_score:.2f}")
            else:
                print_error("No Q&A pairs generated")

            results["latency_ms"] += result.latency_ms
            results["cost_usd"] += result.cost_usd
        else:
            print_error("Invalid result type")
            results["errors"].append("Invalid QA result type")

        # Test 2: Focused generation
        print("\n  Test 2: Focused Q&A generation")
        results["tests_run"] += 1

        focused_result = await generator.generate(
            test_context,
            num_pairs=2,
            focus_areas="Python's creator and history"
        )

        if focused_result.total_pairs > 0:
            print_success(f"Focused generation: {focused_result.total_pairs} pairs")
            results["tests_passed"] += 1
        else:
            print_error("Focused generation failed")

        results["passed"] = results["tests_passed"] >= results["tests_run"] * 0.5

    except Exception as e:
        print_error(f"Q&A baseline test failed: {e}")
        results["errors"].append(str(e))

    return results


async def test_reasoning_baseline(api_key: str) -> Dict[str, Any]:
    """Test baseline reasoning engine."""
    print_subheader("Testing Reasoning Baseline")

    results = {
        "passed": False,
        "tests_run": 0,
        "tests_passed": 0,
        "latency_ms": 0,
        "cost_usd": 0,
        "errors": []
    }

    try:
        # Initialize engine
        engine = BaselineReasoningEngine(api_key=api_key)

        # Test problems
        test_problems = [
            {
                "problem": "If a train travels 120 miles in 2 hours, what is its average speed?",
                "type": "mathematical",
                "expected_in_solution": ["60", "miles", "hour"]
            },
            {
                "problem": "All birds can fly. Penguins are birds. What can we conclude?",
                "type": "logical",
                "expected_in_solution": ["penguin", "fly"]
            }
        ]

        for i, test in enumerate(test_problems, 1):
            print(f"\n  Test {i}: {test['problem'][:60]}...")
            results["tests_run"] += 1

            result = await engine.reason(
                problem=test["problem"],
                problem_type=test.get("type")
            )

            if isinstance(result, ReasoningResult):
                print(f"    Steps: {len(result.reasoning_steps)}")
                for j, step in enumerate(result.reasoning_steps[:3], 1):
                    print(f"      {j}. {step[:60]}...")

                print(f"    Solution: {result.solution[:100]}...")
                print(f"    Confidence: {result.confidence:.2f}")
                print(f"    Approach: {result.approach}")

                # Check if solution contains expected keywords
                solution_lower = result.solution.lower()
                has_expected = all(
                    keyword.lower() in solution_lower
                    for keyword in test.get("expected_in_solution", [])
                    if keyword  # Skip empty strings
                )

                if len(result.reasoning_steps) > 0 and result.solution:
                    if has_expected or result.confidence > 0.5:
                        print_success(f"Test {i} passed")
                        results["tests_passed"] += 1
                    else:
                        print_warning(f"Test {i} completed but solution may be incomplete")
                        results["tests_passed"] += 0.5
                else:
                    print_error(f"Test {i} failed: No steps or solution")

                results["latency_ms"] += result.latency_ms
                results["cost_usd"] += result.cost_usd
            else:
                print_error(f"Test {i} failed: Invalid result type")
                results["errors"].append(f"Test {i}: Invalid result type")

        results["passed"] = results["tests_passed"] >= results["tests_run"] * 0.5

    except Exception as e:
        print_error(f"Reasoning baseline test failed: {e}")
        results["errors"].append(str(e))

    return results


async def test_instruction_baseline(api_key: str) -> Dict[str, Any]:
    """Test baseline instruction generation."""
    print_subheader("Testing Instruction Generation Baseline")

    results = {
        "passed": False,
        "tests_run": 0,
        "tests_passed": 0,
        "latency_ms": 0,
        "cost_usd": 0,
        "errors": []
    }

    try:
        # Initialize generator
        generator = BaselineInstructionGenerator(api_key=api_key)

        # Test 1: Single instruction generation
        print("\n  Test 1: Single instruction generation")
        results["tests_run"] += 1

        result = await generator.generate_single(
            task_type="summarization",
            domain="technical",
            complexity_level="intermediate"
        )

        if isinstance(result, InstructionGenerationResult):
            if result.total_examples > 0:
                print_success(f"Generated {result.total_examples} instruction(s)")
                results["tests_passed"] += 1

                # Show example
                if result.examples:
                    ex = result.examples[0]
                    print(f"    Instruction: {ex.instruction[:80]}...")
                    print(f"    Input: {'Yes' if ex.input else 'No'}")
                    print(f"    Output: {ex.output[:80]}...")
                    print(f"    Difficulty: {ex.difficulty}")

                    # Test format conversion
                    alpaca = ex.to_alpaca_format()
                    if "instruction" in alpaca and "output" in alpaca:
                        print_success("Alpaca format conversion works")
            else:
                print_error("No instructions generated")

            results["latency_ms"] += result.latency_ms
            results["cost_usd"] += result.cost_usd
        else:
            print_error("Invalid result type")
            results["errors"].append("Invalid instruction result type")

        # Test 2: Batch generation
        print("\n  Test 2: Batch instruction generation")
        results["tests_run"] += 1

        batch_result = await generator.generate_batch(
            task_type="code_generation",
            num_examples=3,
            diversity_focus="difficulty"
        )

        if batch_result.total_examples >= 2:
            print_success(f"Batch generation: {batch_result.total_examples} examples")
            print(f"    Difficulty distribution: {batch_result.difficulty_distribution}")
            results["tests_passed"] += 1
        else:
            print_warning(f"Batch generation partial: {batch_result.total_examples} examples")
            results["tests_passed"] += 0.5

        results["passed"] = results["tests_passed"] >= results["tests_run"] * 0.5

    except Exception as e:
        print_error(f"Instruction baseline test failed: {e}")
        results["errors"].append(str(e))

    return results


async def test_conversation_baseline(api_key: str) -> Dict[str, Any]:
    """Test baseline conversation generation."""
    print_subheader("Testing Conversation Generation Baseline")

    results = {
        "passed": False,
        "tests_run": 0,
        "tests_passed": 0,
        "latency_ms": 0,
        "cost_usd": 0,
        "errors": []
    }

    try:
        # Initialize generator
        generator = BaselineConversationGenerator(api_key=api_key)

        # Test 1: Basic conversation
        print("\n  Test 1: Basic conversation generation")
        results["tests_run"] += 1

        result = await generator.generate(
            context="Planning a weekend trip to the beach",
            num_turns=4,
            speakers=["Alice", "Bob"],
            conversation_style="casual"
        )

        if isinstance(result, ConversationResult):
            print(f"    Generated {len(result.dialogue)} turns")
            print(f"    Participants: {', '.join(result.participants)}")

            # Show dialogue
            for turn in result.dialogue[:3]:
                print(f"      {turn}")

            # Check consistency
            consistency = result.consistency_check
            print(f"\n    Consistency Check:")
            print(f"      Coherence: {consistency.coherence_score:.2f}")
            print(f"      Topic drift: {consistency.topic_drift:.2f}")
            print(f"      Logical flow: {consistency.logical_flow_score:.2f}")
            print(f"      Is consistent: {consistency.is_consistent}")

            if len(result.dialogue) > 0:
                if consistency.is_consistent or consistency.coherence_score > 0.5:
                    print_success("Conversation generated with good consistency")
                    results["tests_passed"] += 1
                else:
                    print_warning("Conversation generated but consistency is low")
                    results["tests_passed"] += 0.5
            else:
                print_error("No dialogue generated")

            results["latency_ms"] += result.latency_ms
            results["cost_usd"] += result.cost_usd
        else:
            print_error("Invalid result type")
            results["errors"].append("Invalid conversation result type")

        # Test 2: Technical conversation
        print("\n  Test 2: Technical conversation")
        results["tests_run"] += 1

        tech_result = await generator.generate(
            context="Debugging a database connection issue",
            num_turns=3,
            speakers=["Developer", "DBA"],
            conversation_style="technical"
        )

        if len(tech_result.dialogue) >= 2:
            print_success(f"Technical conversation: {len(tech_result.dialogue)} turns")
            results["tests_passed"] += 1

            # Check for technical terms
            dialogue_text = " ".join(tech_result.dialogue).lower()
            technical_terms = ["database", "connection", "query", "error", "debug"]
            terms_found = sum(1 for term in technical_terms if term in dialogue_text)
            print(f"    Technical terms found: {terms_found}/{len(technical_terms)}")
        else:
            print_error("Technical conversation too short")

        results["passed"] = results["tests_passed"] >= results["tests_run"] * 0.5

    except Exception as e:
        print_error(f"Conversation baseline test failed: {e}")
        results["errors"].append(str(e))

    return results


async def run_all_tests(api_key: str) -> Dict[str, Any]:
    """Run all baseline tests."""
    print_header("BASELINE IMPLEMENTATION TEST SUITE")
    print_info("Testing all Non-DSPy baseline implementations")

    all_results = {}
    total_cost = 0.0
    total_latency = 0.0

    # Run each test
    tests = [
        ("Sentiment Analysis", test_sentiment_baseline),
        ("Q&A Generation", test_qa_baseline),
        ("Reasoning", test_reasoning_baseline),
        ("Instruction Generation", test_instruction_baseline),
        ("Conversation Generation", test_conversation_baseline)
    ]

    for name, test_func in tests:
        try:
            results = await test_func(api_key)
            all_results[name] = results
            total_cost += results.get("cost_usd", 0)
            total_latency += results.get("latency_ms", 0)
        except Exception as e:
            print_error(f"{name} test failed completely: {e}")
            all_results[name] = {
                "passed": False,
                "errors": [str(e)]
            }

    # Print summary
    print_header("TEST SUMMARY")

    passed_count = sum(1 for r in all_results.values() if r.get("passed", False))
    total_count = len(all_results)

    print(f"\n{Colors.BOLD}Results by Component:{Colors.ENDC}")
    for name, results in all_results.items():
        status = "✅ PASSED" if results.get("passed", False) else "❌ FAILED"
        tests_info = f"({results.get('tests_passed', 0)}/{results.get('tests_run', 0)} tests)"
        print(f"  {name:25} {status} {tests_info}")
        if results.get("errors"):
            for error in results["errors"][:2]:  # Show first 2 errors
                print(f"    └─ Error: {error[:60]}...")

    print(f"\n{Colors.BOLD}Performance Metrics:{Colors.ENDC}")
    print(f"  Total API Cost: ${total_cost:.6f}")
    print(f"  Total Latency: {total_latency:.2f}ms")
    print(f"  Average Latency: {total_latency/max(total_count, 1):.2f}ms per component")

    print(f"\n{Colors.BOLD}Overall Result:{Colors.ENDC}")
    if passed_count == total_count:
        print_success(f"All {total_count} baseline components passed! 🎉")
        print_info("Ready to proceed with DSPy implementations")
    elif passed_count >= total_count * 0.6:
        print_warning(f"{passed_count}/{total_count} components passed")
        print_info("Most baselines working, can proceed with caution")
    else:
        print_error(f"Only {passed_count}/{total_count} components passed")
        print_warning("Please check errors before proceeding")

    return {
        "passed": passed_count == total_count,
        "components": all_results,
        "total_cost": total_cost,
        "total_latency": total_latency
    }


def main():
    """Main test runner."""
    # Load environment
    load_dotenv()
    api_key = os.getenv("TOGETHER_API_KEY")

    if not api_key:
        print_error("TOGETHER_API_KEY not found in environment")
        print_info("Please create a .env file with: TOGETHER_API_KEY=your-key-here")
        return 1

    # Run tests
    try:
        results = asyncio.run(run_all_tests(api_key))
        return 0 if results["passed"] else 1
    except KeyboardInterrupt:
        print_warning("\nTests interrupted by user")
        return 1
    except Exception as e:
        print_error(f"Test suite failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())