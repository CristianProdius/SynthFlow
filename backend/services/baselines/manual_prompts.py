"""
Unified baseline generator that wraps all baseline implementations.
Provides a simple interface for the main orchestrator.
"""

from typing import Dict, Any, List, Optional
from .sentiment_baseline import BaselineSentimentAnalyzer
from .qa_baseline import BaselineQAGenerator
from .reasoning_baseline import BaselineReasoningEngine
from .instruction_baseline import BaselineInstructionGenerator
from .conversation_baseline import BaselineConversationGenerator
from .evaluation_baseline import BaselineEvaluationEngine


class BaselineGenerator:
    """Unified interface for all baseline generators."""

    def __init__(self, provider):
        """Initialize all baseline generators."""
        self.provider = provider
        self.sentiment_analyzer = BaselineSentimentAnalyzer(provider.api_key)
        self.qa_generator = BaselineQAGenerator(provider.api_key)
        self.reasoning_engine = BaselineReasoningEngine(provider.api_key)
        self.instruction_generator = BaselineInstructionGenerator(provider.api_key)
        self.conversation_generator = BaselineConversationGenerator(provider.api_key)
        self.evaluation_engine = BaselineEvaluationEngine(provider.api_key)

    async def generate_sentiment(self, text: str) -> Dict[str, Any]:
        """Generate sentiment analysis."""
        result = await self.sentiment_analyzer.analyze(text)
        return {
            "output": {
                "text": text,
                "sentiment": result.sentiment,
                "confidence": result.confidence,
                "reasoning": result.reasoning
            },
            "usage": {"total_tokens": result.tokens_used},
            "model": self.sentiment_analyzer.model,
            "latency_ms": result.latency_ms
        }

    async def generate_qa(self, context: str, num_pairs: int = 3) -> Dict[str, Any]:
        """Generate Q&A pairs."""
        result = await self.qa_generator.generate(context, num_pairs)
        return {
            "output": {
                "context": context,
                "questions": [
                    {"question": qa.question, "answer": qa.answer}
                    for qa in result.qa_pairs
                ],
                "relevance_scores": [qa.relevance_score for qa in result.qa_pairs]
            },
            "usage": {"total_tokens": result.tokens_used},
            "model": self.qa_generator.model,
            "latency_ms": result.latency_ms
        }

    async def generate_reasoning(self, problem: str) -> Dict[str, Any]:
        """Generate reasoning solution."""
        result = await self.reasoning_engine.reason(problem)
        return {
            "output": {
                "problem": problem,
                "reasoning_steps": [
                    {"step": i+1, "explanation": step.description}
                    for i, step in enumerate(result.detailed_steps)
                ],
                "solution": result.solution,
                "confidence": result.confidence
            },
            "usage": {"total_tokens": result.tokens_used},
            "model": self.reasoning_engine.model,
            "latency_ms": result.latency_ms
        }

    async def generate_instruction(
        self,
        task_type: str,
        domain: Optional[str] = None,
        complexity_level: str = "intermediate"
    ) -> Dict[str, Any]:
        """Generate instruction example."""
        result = await self.instruction_generator.generate_single(
            task_type, domain, complexity_level
        )
        return {
            "output": {
                "instruction": result.examples[0].instruction if result.examples else "",
                "input": result.examples[0].input if result.examples else "",
                "output": result.examples[0].output if result.examples else ""
            },
            "usage": {"total_tokens": result.tokens_used},
            "model": self.instruction_generator.model,
            "latency_ms": result.latency_ms
        }

    async def generate_conversation(
        self,
        context: str,
        num_turns: int = 4,
        conversation_style: str = "professional"
    ) -> Dict[str, Any]:
        """Generate conversation."""
        result = await self.conversation_generator.generate(
            context, num_turns, conversation_style
        )
        return {
            "output": {
                "context": context,
                "dialogue": [
                    f"{turn.speaker}: {turn.message}"
                    for turn in result.detailed_turns
                ],
                "consistency_check": f"Score: {result.consistency_check.overall_score:.2f} - {result.consistency_check.issues_found[0] if result.consistency_check.issues_found else 'No issues'}"
            },
            "usage": {"total_tokens": result.tokens_used},
            "model": self.conversation_generator.model,
            "latency_ms": result.latency_ms
        }

    async def generate_evaluation(
        self,
        text: str,
        evaluation_type: str = "quality"
    ) -> Dict[str, Any]:
        """Generate evaluation for text."""
        result = await self.evaluation_engine.evaluate(text, evaluation_type=evaluation_type)
        return {
            "output": {
                "text": text,
                "overall_score": result.overall_score,
                "strengths": result.strengths,
                "weaknesses": result.weaknesses,
                "suggestions": result.suggestions,
                "confidence": result.confidence
            },
            "usage": {"total_tokens": result.tokens_used},
            "model": self.evaluation_engine.model,
            "latency_ms": result.latency_ms
        }