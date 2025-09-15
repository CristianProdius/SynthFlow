#!/usr/bin/env python3
"""
Test script to verify all DSPy signatures are working correctly.
Run this before proceeding to baseline implementation.
"""

import os
import sys
from pathlib import Path
import json
from dotenv import load_dotenv
import dspy
from typing import List

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

# Load environment variables
load_dotenv()

# Import all signatures
from backend.dspy.signatures import (
    SentimentSignature,
    QASignature,
    ReasoningSignature,
    InstructionSignature,
    ConversationSignature,
)


def setup_dspy():
    """Initialize DSPy with Together.ai provider."""
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print("❌ ERROR: TOGETHER_API_KEY not found in environment variables")
        print("Please create a .env file with: TOGETHER_API_KEY=your-key-here")
        sys.exit(1)

    # Configure DSPy with Together.ai
    # DSPy uses litellm under the hood, which requires specific format
    model = "together_ai/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"

    # Set Together API key as environment variable for litellm
    os.environ["TOGETHERAI_API_KEY"] = api_key

    # Use dspy.LM with Together.ai configuration
    together_client = dspy.LM(
        model=model,
        temperature=0.7,
        max_tokens=500,
    )

    dspy.settings.configure(lm=together_client)
    print(f"✅ DSPy configured with Together.ai model: {model}")
    return together_client


def test_sentiment_signature():
    """Test SentimentSignature."""
    print("\n" + "="*60)
    print("Testing SentimentSignature")
    print("="*60)

    # Create a simple predictor
    predictor = dspy.Predict(SentimentSignature)

    # Test input
    test_text = "I absolutely love this new feature! It makes my work so much easier and faster."

    try:
        result = predictor(text=test_text)
        print(f"Input: {test_text}")
        print(f"Sentiment: {result.sentiment}")
        print(f"Confidence: {result.confidence}")
        print(f"Reasoning: {result.reasoning}")
        print("✅ SentimentSignature test passed!")
        return True
    except Exception as e:
        print(f"❌ SentimentSignature test failed: {e}")
        return False


def test_qa_signature():
    """Test QASignature."""
    print("\n" + "="*60)
    print("Testing QASignature")
    print("="*60)

    predictor = dspy.Predict(QASignature)

    test_context = """
    Python is a high-level programming language known for its simplicity and readability.
    It was created by Guido van Rossum and first released in 1991. Python supports
    multiple programming paradigms including procedural, object-oriented, and functional programming.
    """

    try:
        result = predictor(
            context=test_context,
            num_pairs=3
        )
        print(f"Context: {test_context[:100]}...")
        print(f"Questions generated: {result.questions}")
        print(f"Relevance scores: {result.relevance_scores}")
        print("✅ QASignature test passed!")
        return True
    except Exception as e:
        print(f"❌ QASignature test failed: {e}")
        return False


def test_reasoning_signature():
    """Test ReasoningSignature."""
    print("\n" + "="*60)
    print("Testing ReasoningSignature")
    print("="*60)

    predictor = dspy.Predict(ReasoningSignature)

    test_problem = "If a train travels 120 miles in 2 hours, what is its average speed?"

    try:
        result = predictor(problem=test_problem)
        print(f"Problem: {test_problem}")
        print(f"Reasoning steps: {result.reasoning_steps}")
        print(f"Solution: {result.solution}")
        print(f"Confidence: {result.confidence}")
        print("✅ ReasoningSignature test passed!")
        return True
    except Exception as e:
        print(f"❌ ReasoningSignature test failed: {e}")
        return False


def test_instruction_signature():
    """Test InstructionSignature."""
    print("\n" + "="*60)
    print("Testing InstructionSignature")
    print("="*60)

    predictor = dspy.Predict(InstructionSignature)

    try:
        result = predictor(
            task_type="text_summarization",
            domain="news",
            complexity_level="intermediate"
        )
        print(f"Task type: text_summarization")
        print(f"Instruction: {result.instruction}")
        print(f"Input: {result.input if result.input else 'None'}")
        print(f"Output: {result.output[:100]}...")
        print("✅ InstructionSignature test passed!")
        return True
    except Exception as e:
        print(f"❌ InstructionSignature test failed: {e}")
        return False


def test_conversation_signature():
    """Test ConversationSignature."""
    print("\n" + "="*60)
    print("Testing ConversationSignature")
    print("="*60)

    predictor = dspy.Predict(ConversationSignature)

    test_context = "A customer calling to inquire about their recent online order status"

    try:
        result = predictor(
            context=test_context,
            num_turns=4,
            conversation_style="formal"
        )
        print(f"Context: {test_context}")
        print(f"Dialogue turns: {len(result.dialogue)}")
        for turn in result.dialogue[:3]:  # Show first 3 turns
            print(f"  - {turn}")
        print(f"Consistency check: {result.consistency_check[:100]}...")
        print("✅ ConversationSignature test passed!")
        return True
    except Exception as e:
        print(f"❌ ConversationSignature test failed: {e}")
        return False


def main():
    """Run all signature tests."""
    print("\n" + "="*60)
    print("DSPy Signatures Test Suite")
    print("="*60)

    # Setup DSPy with Together.ai
    setup_dspy()

    # Run all tests
    tests = [
        ("Sentiment", test_sentiment_signature),
        ("Q&A", test_qa_signature),
        ("Reasoning", test_reasoning_signature),
        ("Instruction", test_instruction_signature),
        ("Conversation", test_conversation_signature),
    ]

    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"❌ Unexpected error in {name} test: {e}")
            results.append((name, False))

    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:15} {status}")

    print(f"\nTotal: {passed_count}/{total_count} tests passed")

    if passed_count == total_count:
        print("\n🎉 All tests passed! Ready to proceed with baseline implementation.")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("Common issues:")
        print("1. Missing TOGETHER_API_KEY in .env file")
        print("2. Network connectivity issues")
        print("3. API rate limits")
        print("4. Incorrect model name or API configuration")


if __name__ == "__main__":
    main()