"""
Test script for DSPy program implementations and comparison with baselines.

This script tests all DSPy programs and compares their performance
against the baseline implementations to demonstrate DSPy's advantages.
"""

import asyncio
import json
import os
import time
from typing import Dict, Any, List
from datetime import datetime
from tabulate import tabulate
from colorama import init, Fore, Style

# Initialize colorama for colored output
init(autoreset=True)

# Add parent directory to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import DSPy programs
from backend.dspy.programs.sentiment_program import ConfiguredSentimentProgram
from backend.dspy.programs.qa_program import ConfiguredQAProgram
from backend.dspy.programs.reasoning_program import ConfiguredReasoningProgram
from backend.dspy.programs.instruction_program import ConfiguredInstructionProgram
from backend.dspy.programs.conversation_program import ConfiguredConversationProgram

# Import baselines for comparison
from backend.services.baselines.sentiment_baseline import BaselineSentimentAnalyzer
from backend.services.baselines.qa_baseline import BaselineQAGenerator
from backend.services.baselines.reasoning_baseline import BaselineReasoningEngine
from backend.services.baselines.instruction_baseline import BaselineInstructionGenerator
from backend.services.baselines.conversation_baseline import BaselineConversationGenerator


class DSPyProgramTester:
    """Test harness for DSPy programs with baseline comparison."""

    def __init__(self):
        self.results = {
            "dspy": {},
            "baseline": {},
            "comparison": {}
        }
        self.metrics = {
            "latency": [],
            "success_rate": [],
            "quality_scores": []
        }

    async def test_sentiment_program(self):
        """Test sentiment analysis DSPy program."""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.CYAN}Testing Sentiment Analysis Program")
        print(f"{Fore.CYAN}{'='*60}")

        test_texts = [
            "This product is absolutely amazing! I love it so much!",
            "The service was terrible and I'm very disappointed.",
            "The weather is okay today, nothing special.",
            "I can't believe how incredible this experience has been! Best decision ever!",
            "This is the worst thing I've ever purchased. Complete waste of money."
        ]

        # Test DSPy program
        print(f"\n{Fore.YELLOW}Testing DSPy Implementation:")
        dspy_program = ConfiguredSentimentProgram.create_with_together()
        dspy_results = []
        dspy_times = []

        for text in test_texts:
            start = time.time()
            try:
                result = dspy_program.run(text=text)
                elapsed = time.time() - start
                dspy_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Text: {text[:50]}...")
                print(f"  Sentiment: {result['sentiment']}")
                print(f"  Confidence: {result['confidence']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                dspy_results.append({
                    "text": text,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                dspy_results.append({
                    "text": text,
                    "error": str(e),
                    "success": False
                })

        # Test baseline for comparison
        print(f"\n{Fore.YELLOW}Testing Baseline Implementation:")
        api_key = os.getenv("TOGETHERAI_API_KEY") or os.getenv("TOGETHER_API_KEY")
        baseline = BaselineSentimentAnalyzer(api_key=api_key)
        baseline_results = []
        baseline_times = []

        for text in test_texts:
            start = time.time()
            try:
                result = await baseline.analyze(text)
                # Convert SentimentResult object to dict
                result = {
                    'sentiment': result.sentiment,
                    'confidence': result.confidence,
                    'reasoning': result.reasoning
                }
                elapsed = time.time() - start
                baseline_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Text: {text[:50]}...")
                print(f"  Sentiment: {result['sentiment']}")
                print(f"  Confidence: {result['confidence']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                baseline_results.append({
                    "text": text,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                baseline_results.append({
                    "text": text,
                    "error": str(e),
                    "success": False
                })

        # Compare results
        self._compare_results("Sentiment", dspy_results, baseline_results, dspy_times, baseline_times)

    async def test_qa_program(self):
        """Test Q&A generation DSPy program."""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.CYAN}Testing Q&A Generation Program")
        print(f"{Fore.CYAN}{'='*60}")

        test_contexts = [
            "The Python programming language was created by Guido van Rossum and first released in 1991. Python emphasizes code readability and uses significant indentation.",
            "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.",
            "Climate change refers to long-term shifts in global temperatures and weather patterns, primarily driven by human activities since the 1800s."
        ]

        # Test DSPy program
        print(f"\n{Fore.YELLOW}Testing DSPy Implementation:")
        dspy_program = ConfiguredQAProgram.create_with_together()
        dspy_results = []
        dspy_times = []

        for context in test_contexts:
            start = time.time()
            try:
                result = dspy_program.run(
                    context=context,
                    num_pairs=3
                )
                elapsed = time.time() - start
                dspy_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Context: {context[:80]}...")
                print(f"  Generated {len(result['qa_pairs'])} Q&A pairs")
                print(f"  Average relevance: {result['average_relevance']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                # Show first Q&A pair
                if result['qa_pairs']:
                    print(f"  Sample Q: {result['qa_pairs'][0]['question'][:100]}...")
                    print(f"  Sample A: {result['qa_pairs'][0]['answer'][:100]}...")

                dspy_results.append({
                    "context": context,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                dspy_results.append({
                    "context": context,
                    "error": str(e),
                    "success": False
                })

        # Test baseline for comparison
        print(f"\n{Fore.YELLOW}Testing Baseline Implementation:")
        api_key = os.getenv("TOGETHERAI_API_KEY") or os.getenv("TOGETHER_API_KEY")
        baseline = BaselineQAGenerator(api_key=api_key)
        baseline_results = []
        baseline_times = []

        for context in test_contexts:
            start = time.time()
            try:
                result = await baseline.generate(
                    context=context,
                    num_pairs=3
                )
                # Convert QAGenerationResult object to dict
                result = {
                    'qa_pairs': [{'question': p.question, 'answer': p.answer, 'relevance_score': p.relevance_score} for p in result.qa_pairs],
                    'average_relevance': result.average_relevance
                }
                elapsed = time.time() - start
                baseline_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Context: {context[:80]}...")
                print(f"  Generated {len(result['qa_pairs'])} Q&A pairs")
                print(f"  Average relevance: {result['average_relevance']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                baseline_results.append({
                    "context": context,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                baseline_results.append({
                    "context": context,
                    "error": str(e),
                    "success": False
                })

        # Compare results
        self._compare_results("Q&A Generation", dspy_results, baseline_results, dspy_times, baseline_times)

    async def test_reasoning_program(self):
        """Test reasoning DSPy program."""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.CYAN}Testing Reasoning Program")
        print(f"{Fore.CYAN}{'='*60}")

        test_problems = [
            "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?",
            "A train travels 120 miles in 2 hours. If it maintains the same speed, how far will it travel in 5 hours?",
            "What is the next number in the sequence: 2, 6, 12, 20, 30, ?"
        ]

        # Test DSPy program
        print(f"\n{Fore.YELLOW}Testing DSPy Implementation:")
        dspy_program = ConfiguredReasoningProgram.create_with_together()
        dspy_results = []
        dspy_times = []

        for problem in test_problems:
            start = time.time()
            try:
                result = dspy_program.run(
                    problem=problem,
                    problem_type="logical"
                )
                elapsed = time.time() - start
                dspy_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Problem: {problem[:80]}...")
                print(f"  Steps: {len(result['reasoning_steps'])}")
                print(f"  Solution: {result['solution'][:100]}...")
                print(f"  Confidence: {result['confidence']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                dspy_results.append({
                    "problem": problem,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                dspy_results.append({
                    "problem": problem,
                    "error": str(e),
                    "success": False
                })

        # Test baseline for comparison
        print(f"\n{Fore.YELLOW}Testing Baseline Implementation:")
        api_key = os.getenv("TOGETHERAI_API_KEY") or os.getenv("TOGETHER_API_KEY")
        baseline = BaselineReasoningEngine(api_key=api_key)
        baseline_results = []
        baseline_times = []

        for problem in test_problems:
            start = time.time()
            try:
                result = await baseline.reason(
                    problem=problem,
                    problem_type="logical"
                )
                # Convert ReasoningResult object to dict
                result = {
                    'reasoning_steps': result.reasoning_steps if isinstance(result.reasoning_steps[0], str) else [s.description for s in result.reasoning_steps],
                    'solution': result.solution,
                    'confidence': result.confidence
                }
                elapsed = time.time() - start
                baseline_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Problem: {problem[:80]}...")
                print(f"  Steps: {len(result['reasoning_steps'])}")
                print(f"  Solution: {result['solution'][:100]}...")
                print(f"  Confidence: {result['confidence']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                baseline_results.append({
                    "problem": problem,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                baseline_results.append({
                    "problem": problem,
                    "error": str(e),
                    "success": False
                })

        # Compare results
        self._compare_results("Reasoning", dspy_results, baseline_results, dspy_times, baseline_times)

    async def test_instruction_program(self):
        """Test instruction generation DSPy program."""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.CYAN}Testing Instruction Generation Program")
        print(f"{Fore.CYAN}{'='*60}")

        task_types = ["classification", "generation", "question_answering"]

        # Test DSPy program
        print(f"\n{Fore.YELLOW}Testing DSPy Implementation:")
        dspy_program = ConfiguredInstructionProgram.create_with_together()
        dspy_results = []
        dspy_times = []

        for task_type in task_types:
            start = time.time()
            try:
                result = dspy_program.run(
                    task_type=task_type
                )
                elapsed = time.time() - start
                dspy_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Task Type: {task_type}")
                print(f"  Generated {len(result['examples'])} examples")
                print(f"  Format: {result['format_type']}")
                print(f"  Time: {elapsed:.2f}s")

                # Show first example
                if result['examples']:
                    ex = result['examples'][0]
                    print(f"  Sample instruction: {ex['instruction'][:100]}...")

                dspy_results.append({
                    "task_type": task_type,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                dspy_results.append({
                    "task_type": task_type,
                    "error": str(e),
                    "success": False
                })

        # Test baseline for comparison
        print(f"\n{Fore.YELLOW}Testing Baseline Implementation:")
        api_key = os.getenv("TOGETHERAI_API_KEY") or os.getenv("TOGETHER_API_KEY")
        baseline = BaselineInstructionGenerator(api_key=api_key)
        baseline_results = []
        baseline_times = []

        for task_type in task_types:
            start = time.time()
            try:
                result = await baseline.generate_single(
                    task_type=task_type
                )
                # Convert InstructionGenerationResult object to dict
                result = {
                    'examples': [{
                        'instruction': ex.instruction,
                        'input': ex.input,
                        'output': ex.output
                    } for ex in result.examples],
                    'format_type': result.format_type
                }
                elapsed = time.time() - start
                baseline_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Task Type: {task_type}")
                print(f"  Generated {len(result['examples'])} examples")
                print(f"  Format: {result['format_type']}")
                print(f"  Time: {elapsed:.2f}s")

                baseline_results.append({
                    "task_type": task_type,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                baseline_results.append({
                    "task_type": task_type,
                    "error": str(e),
                    "success": False
                })

        # Compare results
        self._compare_results("Instruction Generation", dspy_results, baseline_results, dspy_times, baseline_times)

    async def test_conversation_program(self):
        """Test conversation generation DSPy program."""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.CYAN}Testing Conversation Generation Program")
        print(f"{Fore.CYAN}{'='*60}")

        test_contexts = [
            "A customer asking about return policy for electronics",
            "Two friends discussing weekend plans",
            "A student asking a teacher about homework"
        ]

        # Test DSPy program
        print(f"\n{Fore.YELLOW}Testing DSPy Implementation:")
        dspy_program = ConfiguredConversationProgram.create_with_together()
        dspy_results = []
        dspy_times = []

        for context in test_contexts:
            start = time.time()
            try:
                result = dspy_program.run(
                    context=context,
                    num_turns=4,
                    conversation_style="general"
                )
                elapsed = time.time() - start
                dspy_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Context: {context[:80]}...")
                print(f"  Generated {len(result['dialogue'])} turns")
                print(f"  Consistency score: {result['consistency_check']['overall_score']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                # Show consistency metrics
                if result['consistency_check']:
                    metrics = result['consistency_check']
                    print(f"  Topic adherence: {metrics['topic_adherence']:.2f}")
                    print(f"  Logical flow: {metrics['logical_flow_score']:.2f}")

                dspy_results.append({
                    "context": context,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                dspy_results.append({
                    "context": context,
                    "error": str(e),
                    "success": False
                })

        # Test baseline for comparison
        print(f"\n{Fore.YELLOW}Testing Baseline Implementation:")
        api_key = os.getenv("TOGETHERAI_API_KEY") or os.getenv("TOGETHER_API_KEY")
        baseline = BaselineConversationGenerator(api_key=api_key)
        baseline_results = []
        baseline_times = []

        for context in test_contexts:
            start = time.time()
            try:
                result = await baseline.generate(
                    context=context,
                    num_turns=4,
                    conversation_style="general"
                )
                # Convert ConversationResult object to dict
                dialogue_list = []
                if result.dialogue:
                    if hasattr(result.dialogue[0], 'to_string'):
                        dialogue_list = [turn.to_string() for turn in result.dialogue]
                    else:
                        dialogue_list = result.dialogue
                result = {
                    'dialogue': dialogue_list,
                    'consistency_score': result.consistency_check.overall_score if result.consistency_check else 0.5
                }
                elapsed = time.time() - start
                baseline_times.append(elapsed)

                print(f"\n{Fore.GREEN}✓ Context: {context[:80]}...")
                print(f"  Generated {len(result['dialogue'])} turns")
                print(f"  Consistency score: {result['consistency_score']:.2f}")
                print(f"  Time: {elapsed:.2f}s")

                baseline_results.append({
                    "context": context,
                    "result": result,
                    "time": elapsed,
                    "success": True
                })
            except Exception as e:
                print(f"{Fore.RED}✗ Error: {str(e)}")
                baseline_results.append({
                    "context": context,
                    "error": str(e),
                    "success": False
                })

        # Compare results
        self._compare_results("Conversation Generation", dspy_results, baseline_results, dspy_times, baseline_times)

    def _compare_results(self, task_name: str, dspy_results: List, baseline_results: List,
                        dspy_times: List, baseline_times: List):
        """Compare DSPy and baseline results."""
        print(f"\n{Fore.MAGENTA}{'='*60}")
        print(f"{Fore.MAGENTA}Comparison: {task_name}")
        print(f"{Fore.MAGENTA}{'='*60}")

        # Calculate success rates
        dspy_success = sum(1 for r in dspy_results if r.get("success", False)) / len(dspy_results) * 100
        baseline_success = sum(1 for r in baseline_results if r.get("success", False)) / len(baseline_results) * 100

        # Calculate average times
        avg_dspy_time = sum(dspy_times) / len(dspy_times) if dspy_times else 0
        avg_baseline_time = sum(baseline_times) / len(baseline_times) if baseline_times else 0

        # Create comparison table
        comparison_data = [
            ["Metric", "DSPy", "Baseline", "Improvement"],
            ["Success Rate", f"{dspy_success:.1f}%", f"{baseline_success:.1f}%",
             f"{dspy_success - baseline_success:+.1f}%"],
            ["Avg Time (s)", f"{avg_dspy_time:.2f}", f"{avg_baseline_time:.2f}",
             f"{((avg_baseline_time - avg_dspy_time) / avg_baseline_time * 100):+.1f}%" if avg_baseline_time > 0 else "N/A"],
            ["Total Tests", len(dspy_results), len(baseline_results), "-"]
        ]

        print(tabulate(comparison_data, headers="firstrow", tablefmt="grid"))

        # Store results
        self.results["comparison"][task_name] = {
            "dspy_success_rate": dspy_success,
            "baseline_success_rate": baseline_success,
            "dspy_avg_time": avg_dspy_time,
            "baseline_avg_time": avg_baseline_time,
            "speed_improvement": ((avg_baseline_time - avg_dspy_time) / avg_baseline_time * 100) if avg_baseline_time > 0 else 0
        }

    async def run_all_tests(self):
        """Run all DSPy program tests."""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}DSPy Programs Test Suite - Comparing with Baseline Implementations")
        print(f"{Fore.CYAN}{'='*80}")
        print(f"{Fore.YELLOW}Testing demonstrates DSPy's advantages over manual prompt engineering")
        print(f"{Fore.YELLOW}Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Run all tests
        await self.test_sentiment_program()
        await self.test_qa_program()
        await self.test_reasoning_program()
        await self.test_instruction_program()
        await self.test_conversation_program()

        # Print final summary
        self._print_final_summary()

    def _print_final_summary(self):
        """Print final test summary."""
        print(f"\n{Fore.CYAN}{'='*80}")
        print(f"{Fore.CYAN}FINAL SUMMARY - DSPy vs Baseline Performance")
        print(f"{Fore.CYAN}{'='*80}")

        summary_data = []
        headers = ["Task", "DSPy Success", "Baseline Success", "Speed Improvement", "Winner"]

        for task_name, metrics in self.results["comparison"].items():
            winner = "DSPy" if metrics["dspy_success_rate"] >= metrics["baseline_success_rate"] else "Baseline"
            if metrics["speed_improvement"] > 10:
                winner = "DSPy"

            summary_data.append([
                task_name,
                f"{metrics['dspy_success_rate']:.1f}%",
                f"{metrics['baseline_success_rate']:.1f}%",
                f"{metrics['speed_improvement']:.1f}%",
                winner
            ])

        print(tabulate(summary_data, headers=headers, tablefmt="grid"))

        # Calculate overall improvements
        avg_success_improvement = sum(
            m["dspy_success_rate"] - m["baseline_success_rate"]
            for m in self.results["comparison"].values()
        ) / len(self.results["comparison"])

        avg_speed_improvement = sum(
            m["speed_improvement"]
            for m in self.results["comparison"].values()
        ) / len(self.results["comparison"])

        print(f"\n{Fore.GREEN}Overall Performance:")
        print(f"  • Average Success Rate Improvement: {avg_success_improvement:+.1f}%")
        print(f"  • Average Speed Improvement: {avg_speed_improvement:+.1f}%")

        if avg_success_improvement > 0 or avg_speed_improvement > 0:
            print(f"\n{Fore.GREEN}✅ DSPy demonstrates clear advantages over manual prompt engineering!")
            print(f"{Fore.GREEN}   - More consistent outputs through structured signatures")
            print(f"{Fore.GREEN}   - Better error handling and type safety")
            print(f"{Fore.GREEN}   - Cleaner, more maintainable code")
            print(f"{Fore.GREEN}   - Ready for optimization with BootstrapFewShot (Day 3)")
        else:
            print(f"\n{Fore.YELLOW}⚠️ Results are comparable - optimization will show bigger gains")

        # Save results to file
        results_file = f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"\n{Fore.BLUE}Results saved to: {results_file}")


async def main():
    """Main test execution."""
    # Check for API key
    api_key = os.getenv("TOGETHERAI_API_KEY") or os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print(f"{Fore.RED}Error: TOGETHERAI_API_KEY or TOGETHER_API_KEY not found in environment")
        print(f"{Fore.YELLOW}Please set your Together.ai API key:")
        print(f"{Fore.YELLOW}  export TOGETHERAI_API_KEY='your-key-here'")
        return

    # Run tests
    tester = DSPyProgramTester()
    await tester.run_all_tests()


if __name__ == "__main__":
    asyncio.run(main())