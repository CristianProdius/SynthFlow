"""
Integration test for the full pipeline: Together.ai provider → DSPy program → output validation → storage.
Tests that all components work together correctly.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, AsyncMock
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import asyncio
from datetime import datetime
from pathlib import Path

import dspy
from backend.services.providers.together_provider import TogetherProvider
from backend.dspy.programs import (
    SentimentAnalysisProgram,
    QAGenerationProgram,
    ReasoningProgram,
    InstructionProgram,
    ConversationProgram
)
from backend.services.tracking.validator import OutputValidator, TaskType, ValidationLevel
from backend.storage.database import DatabaseManager
from backend.storage.file_export import FileExporter
from backend.services.tracking.cost_tracker import CostTracker


class TestFullPipeline:
    """Test the complete data generation pipeline."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_together_client = Mock()
        self.validator = OutputValidator(ValidationLevel.MODERATE)
        self.cost_tracker = CostTracker()
        self.db_manager = DatabaseManager(":memory:")  # In-memory database for testing
        self.file_exporter = FileExporter("tests/test_outputs")

    @patch('backend.services.providers.together_provider.Together')
    @patch('dspy.settings.configure')
    async def test_sentiment_pipeline(self, mock_dspy_config, mock_together_class):
        """Test sentiment analysis pipeline from provider to storage."""

        # Setup mocks
        mock_together_instance = AsyncMock()
        mock_together_class.return_value = mock_together_instance

        # Mock Together.ai response
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content=json.dumps({
                "sentiment": "positive",
                "confidence": "0.95",
                "reasoning": "The text contains positive indicators"
            })))
        ]
        mock_response.usage = Mock(
            prompt_tokens=50,
            completion_tokens=100,
            total_tokens=150
        )
        mock_together_instance.chat.completions.create = AsyncMock(return_value=mock_response)

        # Initialize provider
        provider = TogetherProvider(api_key="test-key")
        provider.client = mock_together_instance

        # Configure DSPy
        mock_lm = Mock()
        mock_lm.request = Mock(return_value=json.dumps({
            "sentiment": "positive",
            "confidence": "0.95",
            "reasoning": "The text contains positive indicators"
        }))
        mock_dspy_config.return_value = None

        # Create program
        program = SentimentAnalysisProgram()
        program.predictor = Mock(return_value=Mock(
            sentiment="positive",
            confidence="0.95",
            reasoning="The text contains positive indicators"
        ))

        # Generate data
        input_text = "This product is absolutely amazing!"
        result = program.forward(text=input_text)

        # Validate output
        validation = self.validator.validate({
            "text": input_text,
            "sentiment": result.sentiment,
            "confidence": float(result.confidence),
            "reasoning": result.reasoning
        }, TaskType.SENTIMENT)

        assert validation.is_valid
        assert validation.score > 0.8

        # Track cost
        cost = self.cost_tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage={"total_tokens": 150},
            dataset_id="test-sentiment-dataset"
        )

        assert cost > 0

        # Store in database
        self.db_manager.save_generation({
            "dataset_id": "test-sentiment-dataset",
            "example_id": "test-001",
            "input": input_text,
            "output": {
                "sentiment": result.sentiment,
                "confidence": result.confidence,
                "reasoning": result.reasoning
            },
            "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "cost_usd": cost,
            "validation_score": validation.score,
            "timestamp": datetime.now().isoformat()
        })

        # Verify storage
        stored_data = self.db_manager.get_dataset("test-sentiment-dataset")
        assert len(stored_data) == 1
        assert stored_data[0]["example_id"] == "test-001"

    @patch('backend.services.providers.together_provider.Together')
    @patch('dspy.settings.configure')
    async def test_qa_generation_pipeline(self, mock_dspy_config, mock_together_class):
        """Test Q&A generation pipeline from provider to storage."""

        # Setup mocks
        mock_together_instance = AsyncMock()
        mock_together_class.return_value = mock_together_instance

        # Mock Together.ai response
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content=json.dumps({
                "questions": [
                    {"question": "What is Python?", "answer": "A programming language"},
                    {"question": "Who created Python?", "answer": "Guido van Rossum"}
                ],
                "relevance_scores": [0.9, 0.85]
            })))
        ]
        mock_response.usage = Mock(total_tokens=200)
        mock_together_instance.chat.completions.create = AsyncMock(return_value=mock_response)

        # Initialize provider
        provider = TogetherProvider(api_key="test-key")
        provider.client = mock_together_instance

        # Create program
        program = QAGenerationProgram()
        program.predictor = Mock(return_value=Mock(
            questions=json.dumps([
                {"question": "What is Python?", "answer": "A programming language"},
                {"question": "Who created Python?", "answer": "Guido van Rossum"}
            ]),
            relevance_scores=json.dumps([0.9, 0.85])
        ))

        # Generate data
        context = "Python is a high-level programming language created by Guido van Rossum."
        result = program.forward(context=context, num_pairs=2)

        # Validate output
        validation = self.validator.validate({
            "context": context,
            "questions": json.loads(result.questions),
            "relevance_scores": json.loads(result.relevance_scores)
        }, TaskType.QA_SIMPLE)

        assert validation.is_valid

        # Track cost
        cost = self.cost_tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage={"total_tokens": 200},
            dataset_id="test-qa-dataset"
        )

        # Store and export
        self.db_manager.save_generation({
            "dataset_id": "test-qa-dataset",
            "example_id": "qa-001",
            "input": context,
            "output": {
                "questions": json.loads(result.questions),
                "relevance_scores": json.loads(result.relevance_scores)
            },
            "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "cost_usd": cost,
            "validation_score": validation.score
        })

        # Export to file
        export_path = self.file_exporter.export_dataset(
            dataset_id="test-qa-dataset",
            data=[{
                "context": context,
                "questions": json.loads(result.questions),
                "relevance_scores": json.loads(result.relevance_scores)
            }],
            format="jsonl"
        )

        assert Path(export_path).exists()

    @patch('backend.services.providers.together_provider.Together')
    async def test_batch_processing_pipeline(self, mock_together_class):
        """Test batch processing of multiple examples through the pipeline."""

        # Setup mock
        mock_together_instance = AsyncMock()
        mock_together_class.return_value = mock_together_instance

        # Mock multiple responses
        mock_responses = []
        for i in range(5):
            mock_response = Mock()
            mock_response.choices = [
                Mock(message=Mock(content=json.dumps({
                    "sentiment": "positive" if i % 2 == 0 else "negative",
                    "confidence": str(0.8 + i * 0.02),
                    "reasoning": f"Analysis for example {i}"
                })))
            ]
            mock_response.usage = Mock(total_tokens=100 + i * 10)
            mock_responses.append(mock_response)

        mock_together_instance.chat.completions.create = AsyncMock(side_effect=mock_responses)

        # Initialize provider
        provider = TogetherProvider(api_key="test-key")
        provider.client = mock_together_instance

        # Process batch
        dataset_id = "batch-test"
        total_cost = 0
        successful_examples = 0

        for i in range(5):
            try:
                # Generate
                response = await provider.generate(
                    prompt=f"Analyze sentiment: Example text {i}",
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
                )

                # Parse response
                output = json.loads(response["text"])

                # Validate
                validation = self.validator.validate({
                    "text": f"Example text {i}",
                    "sentiment": output["sentiment"],
                    "confidence": float(output["confidence"]),
                    "reasoning": output["reasoning"]
                }, TaskType.SENTIMENT)

                if validation.is_valid:
                    successful_examples += 1

                # Track cost
                cost = self.cost_tracker.calculate_cost(
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    token_usage=response["usage"],
                    dataset_id=dataset_id
                )
                total_cost += cost

                # Store
                self.db_manager.save_generation({
                    "dataset_id": dataset_id,
                    "example_id": f"batch-{i}",
                    "input": f"Example text {i}",
                    "output": output,
                    "validation_score": validation.score,
                    "cost_usd": cost
                })

            except Exception as e:
                print(f"Failed to process example {i}: {e}")

        # Verify batch results
        assert successful_examples >= 4  # At least 80% success rate
        assert total_cost > 0

        dataset_cost = self.cost_tracker.get_dataset_cost(dataset_id)
        assert dataset_cost["example_count"] == 5

        stored_data = self.db_manager.get_dataset(dataset_id)
        assert len(stored_data) == 5

    @patch('backend.services.providers.together_provider.Together')
    async def test_error_handling_in_pipeline(self, mock_together_class):
        """Test error handling throughout the pipeline."""

        # Setup mock to fail
        mock_together_instance = AsyncMock()
        mock_together_class.return_value = mock_together_instance

        # Simulate API error
        mock_together_instance.chat.completions.create = AsyncMock(
            side_effect=Exception("API rate limit exceeded")
        )

        # Initialize provider
        provider = TogetherProvider(api_key="test-key")
        provider.client = mock_together_instance

        # Attempt generation
        with pytest.raises(Exception) as exc_info:
            await provider.generate(
                prompt="Test prompt",
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
            )

        assert "rate limit" in str(exc_info.value).lower()

        # Verify no data was stored
        stored_data = self.db_manager.get_dataset("error-test")
        assert len(stored_data) == 0

        # Verify no cost was tracked
        dataset_cost = self.cost_tracker.get_dataset_cost("error-test")
        assert dataset_cost["example_count"] == 0

    @patch('backend.services.providers.together_provider.Together')
    async def test_optimization_pipeline(self, mock_together_class):
        """Test DSPy optimization impact on the pipeline."""

        # Setup mock
        mock_together_instance = AsyncMock()
        mock_together_class.return_value = mock_together_instance

        # Mock responses for baseline
        baseline_response = Mock()
        baseline_response.choices = [
            Mock(message=Mock(content=json.dumps({
                "sentiment": "positive",
                "confidence": "0.7",
                "reasoning": "Basic analysis"
            })))
        ]
        baseline_response.usage = Mock(total_tokens=200)

        # Mock responses for optimized
        optimized_response = Mock()
        optimized_response.choices = [
            Mock(message=Mock(content=json.dumps({
                "sentiment": "positive",
                "confidence": "0.95",
                "reasoning": "Detailed analysis with clear indicators of positive sentiment"
            })))
        ]
        optimized_response.usage = Mock(total_tokens=150)  # More efficient

        mock_together_instance.chat.completions.create = AsyncMock(
            side_effect=[baseline_response, optimized_response]
        )

        # Initialize provider
        provider = TogetherProvider(api_key="test-key")
        provider.client = mock_together_instance

        # Test baseline
        baseline_result = await provider.generate(
            prompt="Analyze: Great product!",
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        )
        baseline_output = json.loads(baseline_result["text"])
        baseline_validation = self.validator.validate({
            "text": "Great product!",
            "sentiment": baseline_output["sentiment"],
            "confidence": float(baseline_output["confidence"]),
            "reasoning": baseline_output["reasoning"]
        }, TaskType.SENTIMENT)

        baseline_cost = self.cost_tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage=baseline_result["usage"],
            dataset_id="baseline"
        )

        # Test optimized
        optimized_result = await provider.generate(
            prompt="Analyze with optimization: Great product!",
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
        )
        optimized_output = json.loads(optimized_result["text"])
        optimized_validation = self.validator.validate({
            "text": "Great product!",
            "sentiment": optimized_output["sentiment"],
            "confidence": float(optimized_output["confidence"]),
            "reasoning": optimized_output["reasoning"]
        }, TaskType.SENTIMENT)

        optimized_cost = self.cost_tracker.calculate_cost(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            token_usage=optimized_result["usage"],
            dataset_id="optimized"
        )

        # Compare results
        assert optimized_validation.score > baseline_validation.score  # Better quality
        assert optimized_cost < baseline_cost  # Lower cost
        assert float(optimized_output["confidence"]) > float(baseline_output["confidence"])
        assert len(optimized_output["reasoning"]) > len(baseline_output["reasoning"])

    async def test_storage_and_retrieval(self):
        """Test data storage and retrieval functionality."""

        # Store multiple examples
        dataset_id = "storage-test"
        examples = []

        for i in range(10):
            example = {
                "dataset_id": dataset_id,
                "example_id": f"store-{i}",
                "input": f"Input text {i}",
                "output": {
                    "sentiment": "positive" if i % 2 == 0 else "negative",
                    "confidence": 0.8 + i * 0.01
                },
                "model": "test-model",
                "cost_usd": 0.001 * i,
                "validation_score": 0.9 - i * 0.01,
                "timestamp": datetime.now().isoformat()
            }
            self.db_manager.save_generation(example)
            examples.append(example)

        # Retrieve and verify
        stored_data = self.db_manager.get_dataset(dataset_id)
        assert len(stored_data) == 10

        # Test filtering
        positive_only = [e for e in stored_data if e["output"]["sentiment"] == "positive"]
        assert len(positive_only) == 5

        # Test sorting by validation score
        sorted_data = sorted(stored_data, key=lambda x: x["validation_score"], reverse=True)
        assert sorted_data[0]["validation_score"] == 0.9

        # Test export formats
        for format in ["jsonl", "csv", "parquet"]:
            export_path = self.file_exporter.export_dataset(
                dataset_id=dataset_id,
                data=stored_data,
                format=format
            )
            assert Path(export_path).exists()

    async def test_model_switching_in_pipeline(self):
        """Test switching between models based on task requirements."""

        tasks = [
            (TaskType.SENTIMENT, "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"),
            (TaskType.QA_COMPLEX, "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"),
            (TaskType.REASONING, "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"),
            (TaskType.INSTRUCTION, "mistralai/Mixtral-8x7B-Instruct-v0.1"),
        ]

        for task_type, expected_model in tasks:
            optimal_model = self.cost_tracker.get_optimal_model_for_task(task_type.value.lower())
            assert optimal_model == expected_model

            # Track cost for this model
            cost = self.cost_tracker.calculate_cost(
                model=optimal_model,
                token_usage={"total_tokens": 100},
                dataset_id=f"test-{task_type.value}"
            )

            # Verify different costs for different models
            if "70B" in optimal_model:
                assert cost > 0.00008  # More expensive
            else:
                assert cost < 0.00008  # Less expensive

    async def test_validation_levels_in_pipeline(self):
        """Test different validation levels in the pipeline."""

        output = {
            "text": "Test",
            "sentiment": "positive",
            "confidence": 0.5,  # Low confidence
            "reasoning": "Short"  # Too short
        }

        # Strict validation
        strict_validator = OutputValidator(ValidationLevel.STRICT)
        strict_result = strict_validator.validate(output, TaskType.SENTIMENT)

        # Moderate validation
        moderate_validator = OutputValidator(ValidationLevel.MODERATE)
        moderate_result = moderate_validator.validate(output, TaskType.SENTIMENT)

        # Lenient validation
        lenient_validator = OutputValidator(ValidationLevel.LENIENT)
        lenient_result = lenient_validator.validate(output, TaskType.SENTIMENT)

        # Strict should have lowest score
        assert strict_result.score < moderate_result.score
        assert moderate_result.score < lenient_result.score

        # Lenient should still pass
        assert lenient_result.is_valid
        # Strict might fail
        assert not strict_result.is_valid or strict_result.score < 0.7


class TestPipelinePerformance:
    """Test performance characteristics of the pipeline."""

    @pytest.mark.asyncio
    async def test_concurrent_generation(self):
        """Test concurrent generation of multiple examples."""

        async def generate_example(i):
            await asyncio.sleep(0.01)  # Simulate API call
            return {
                "id": i,
                "sentiment": "positive",
                "confidence": 0.9
            }

        # Generate 10 examples concurrently
        start_time = asyncio.get_event_loop().time()
        tasks = [generate_example(i) for i in range(10)]
        results = await asyncio.gather(*tasks)
        end_time = asyncio.get_event_loop().time()

        # Should be much faster than sequential (0.1s sequential vs ~0.01s concurrent)
        assert (end_time - start_time) < 0.05
        assert len(results) == 10

    @pytest.mark.asyncio
    async def test_rate_limiting(self):
        """Test rate limiting in the pipeline."""

        from backend.services.providers.rate_limiter import RateLimiter

        rate_limiter = RateLimiter(max_requests_per_second=5)

        async def make_request(i):
            async with rate_limiter:
                return {"id": i}

        # Try to make 10 requests
        start_time = asyncio.get_event_loop().time()
        tasks = [make_request(i) for i in range(10)]
        results = await asyncio.gather(*tasks)
        end_time = asyncio.get_event_loop().time()

        # Should take at least 2 seconds (10 requests at 5/sec)
        assert (end_time - start_time) >= 1.8
        assert len(results) == 10

    @pytest.mark.asyncio
    async def test_caching_in_pipeline(self):
        """Test caching of optimized programs."""

        from backend.services.caching.program_cache import ProgramCache

        cache = ProgramCache()

        # First call - should miss cache
        program_key = "sentiment_optimized_v1"
        program = cache.get(program_key)
        assert program is None

        # Store in cache
        mock_program = Mock(spec=SentimentAnalysisProgram)
        cache.set(program_key, mock_program)

        # Second call - should hit cache
        cached_program = cache.get(program_key)
        assert cached_program is mock_program

        # Verify cache stats
        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])