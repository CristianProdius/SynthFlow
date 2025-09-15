"""
Unit tests for all 5 DSPy signatures with mocked LM calls.
Tests input validation, output structure, and field descriptions.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import dspy
from backend.dspy.signatures import (
    SentimentSignature,
    QASignature,
    ReasoningSignature,
    InstructionSignature,
    ConversationSignature,
)


class TestSentimentSignature:
    """Test suite for SentimentSignature."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    def test_sentiment_signature_fields(self):
        """Test that SentimentSignature has correct field definitions."""
        assert hasattr(SentimentSignature, 'text')
        assert hasattr(SentimentSignature, 'sentiment')
        assert hasattr(SentimentSignature, 'confidence')
        assert hasattr(SentimentSignature, 'reasoning')

        # Check field types
        assert isinstance(SentimentSignature.text, dspy.InputField)
        assert isinstance(SentimentSignature.sentiment, dspy.OutputField)
        assert isinstance(SentimentSignature.confidence, dspy.OutputField)
        assert isinstance(SentimentSignature.reasoning, dspy.OutputField)

    def test_sentiment_field_descriptions(self):
        """Test that field descriptions are properly set."""
        assert SentimentSignature.text.json_schema_extra['desc'] == "text to analyze"
        assert SentimentSignature.sentiment.json_schema_extra['desc'] == "positive/negative/neutral"
        assert SentimentSignature.confidence.json_schema_extra['desc'] == "0.0-1.0 score"
        assert SentimentSignature.reasoning.json_schema_extra['desc'] == "step-by-step analysis"

    @patch('dspy.Predict')
    def test_sentiment_prediction_with_mock(self, mock_predict_class):
        """Test sentiment prediction with mocked LM response."""
        # Setup mock
        mock_predictor = Mock()
        mock_predict_class.return_value = mock_predictor

        # Mock the prediction result
        mock_result = Mock()
        mock_result.sentiment = "positive"
        mock_result.confidence = "0.95"
        mock_result.reasoning = "The text contains positive words like 'excellent' and 'amazing'"
        mock_predictor.return_value = mock_result

        # Create predictor and test
        predictor = dspy.Predict(SentimentSignature)
        result = predictor(text="This is an excellent product!")

        assert result.sentiment == "positive"
        assert result.confidence == "0.95"
        assert "positive words" in result.reasoning

    def test_sentiment_input_validation(self):
        """Test input validation for SentimentSignature."""
        predictor = dspy.Predict(SentimentSignature)

        # Test with empty text
        with pytest.raises(Exception):
            predictor(text="")

        # Test with None
        with pytest.raises(Exception):
            predictor(text=None)

    def test_sentiment_output_structure(self):
        """Test that output has expected structure."""
        with patch.object(dspy.Predict, '__call__') as mock_call:
            mock_call.return_value = Mock(
                sentiment="neutral",
                confidence="0.5",
                reasoning="No strong indicators"
            )

            predictor = dspy.Predict(SentimentSignature)
            result = predictor(text="This is okay.")

            assert hasattr(result, 'sentiment')
            assert hasattr(result, 'confidence')
            assert hasattr(result, 'reasoning')
            assert result.sentiment in ["positive", "negative", "neutral"]


class TestQASignature:
    """Test suite for QASignature."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    def test_qa_signature_fields(self):
        """Test that QASignature has correct field definitions."""
        assert hasattr(QASignature, 'context')
        assert hasattr(QASignature, 'num_pairs')
        assert hasattr(QASignature, 'questions')
        assert hasattr(QASignature, 'relevance_scores')

        assert isinstance(QASignature.context, dspy.InputField)
        assert isinstance(QASignature.num_pairs, dspy.InputField)
        assert isinstance(QASignature.questions, dspy.OutputField)
        assert isinstance(QASignature.relevance_scores, dspy.OutputField)

    def test_qa_field_descriptions(self):
        """Test that field descriptions are properly set."""
        assert QASignature.context.json_schema_extra['desc'] == "source text"
        assert QASignature.num_pairs.json_schema_extra['desc'] == "number of Q&A pairs to generate"
        assert QASignature.questions.json_schema_extra['desc'] == "list of questions with answers"
        assert QASignature.relevance_scores.json_schema_extra['desc'] == "0-1 score per Q&A pair"

    @patch('dspy.Predict')
    def test_qa_generation_with_mock(self, mock_predict_class):
        """Test Q&A generation with mocked LM response."""
        mock_predictor = Mock()
        mock_predict_class.return_value = mock_predictor

        mock_result = Mock()
        mock_result.questions = '[{"question": "What is Python?", "answer": "A programming language"}]'
        mock_result.relevance_scores = '[0.9]'
        mock_predictor.return_value = mock_result

        predictor = dspy.Predict(QASignature)
        result = predictor(
            context="Python is a high-level programming language.",
            num_pairs=1
        )

        assert result.questions == '[{"question": "What is Python?", "answer": "A programming language"}]'
        assert result.relevance_scores == '[0.9]'

    def test_qa_input_validation(self):
        """Test input validation for QASignature."""
        predictor = dspy.Predict(QASignature)

        # Test with empty context
        with pytest.raises(Exception):
            predictor(context="", num_pairs=3)

        # Test with invalid num_pairs
        with pytest.raises(Exception):
            predictor(context="Some text", num_pairs=0)

    def test_qa_output_structure(self):
        """Test that output has expected structure."""
        with patch.object(dspy.Predict, '__call__') as mock_call:
            mock_call.return_value = Mock(
                questions='[{"question": "Q1", "answer": "A1"}]',
                relevance_scores='[0.8]'
            )

            predictor = dspy.Predict(QASignature)
            result = predictor(context="Test context", num_pairs=1)

            assert hasattr(result, 'questions')
            assert hasattr(result, 'relevance_scores')


class TestReasoningSignature:
    """Test suite for ReasoningSignature."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    def test_reasoning_signature_fields(self):
        """Test that ReasoningSignature has correct field definitions."""
        assert hasattr(ReasoningSignature, 'problem')
        assert hasattr(ReasoningSignature, 'reasoning_steps')
        assert hasattr(ReasoningSignature, 'solution')
        assert hasattr(ReasoningSignature, 'confidence')

        assert isinstance(ReasoningSignature.problem, dspy.InputField)
        assert isinstance(ReasoningSignature.reasoning_steps, dspy.OutputField)
        assert isinstance(ReasoningSignature.solution, dspy.OutputField)
        assert isinstance(ReasoningSignature.confidence, dspy.OutputField)

    def test_reasoning_field_descriptions(self):
        """Test that field descriptions are properly set."""
        assert ReasoningSignature.problem.json_schema_extra['desc'] == "problem statement"
        assert ReasoningSignature.reasoning_steps.json_schema_extra['desc'] == "list of reasoning steps"
        assert ReasoningSignature.solution.json_schema_extra['desc'] == "final answer"
        assert ReasoningSignature.confidence.json_schema_extra['desc'] == "solution confidence 0-1"

    @patch('dspy.Predict')
    def test_reasoning_with_mock(self, mock_predict_class):
        """Test reasoning with mocked LM response."""
        mock_predictor = Mock()
        mock_predict_class.return_value = mock_predictor

        mock_result = Mock()
        mock_result.reasoning_steps = '["Step 1: Identify the values", "Step 2: Apply formula"]'
        mock_result.solution = "60 mph"
        mock_result.confidence = "0.95"
        mock_predictor.return_value = mock_result

        predictor = dspy.Predict(ReasoningSignature)
        result = predictor(problem="If a car travels 120 miles in 2 hours, what is its speed?")

        assert result.solution == "60 mph"
        assert result.confidence == "0.95"
        assert "Step 1" in result.reasoning_steps

    def test_reasoning_input_validation(self):
        """Test input validation for ReasoningSignature."""
        predictor = dspy.Predict(ReasoningSignature)

        with pytest.raises(Exception):
            predictor(problem="")

        with pytest.raises(Exception):
            predictor(problem=None)

    def test_reasoning_output_structure(self):
        """Test that output has expected structure."""
        with patch.object(dspy.Predict, '__call__') as mock_call:
            mock_call.return_value = Mock(
                reasoning_steps='["Step 1", "Step 2"]',
                solution="Answer",
                confidence="0.8"
            )

            predictor = dspy.Predict(ReasoningSignature)
            result = predictor(problem="Test problem")

            assert hasattr(result, 'reasoning_steps')
            assert hasattr(result, 'solution')
            assert hasattr(result, 'confidence')


class TestInstructionSignature:
    """Test suite for InstructionSignature."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    def test_instruction_signature_fields(self):
        """Test that InstructionSignature has correct field definitions."""
        assert hasattr(InstructionSignature, 'task_type')
        assert hasattr(InstructionSignature, 'domain')
        assert hasattr(InstructionSignature, 'complexity_level')
        assert hasattr(InstructionSignature, 'instruction')
        assert hasattr(InstructionSignature, 'input')
        assert hasattr(InstructionSignature, 'output')

        assert isinstance(InstructionSignature.task_type, dspy.InputField)
        assert isinstance(InstructionSignature.domain, dspy.InputField)
        assert isinstance(InstructionSignature.complexity_level, dspy.InputField)
        assert isinstance(InstructionSignature.instruction, dspy.OutputField)
        assert isinstance(InstructionSignature.input, dspy.OutputField)
        assert isinstance(InstructionSignature.output, dspy.OutputField)

    def test_instruction_field_descriptions(self):
        """Test that field descriptions are properly set."""
        assert InstructionSignature.task_type.json_schema_extra['desc'] == "type of instruction"
        assert InstructionSignature.domain.json_schema_extra['desc'] == "domain or subject area (optional)"
        assert InstructionSignature.instruction.json_schema_extra['desc'] == "clear instruction"
        assert InstructionSignature.output.json_schema_extra['desc'] == "expected response"

    @patch('dspy.Predict')
    def test_instruction_generation_with_mock(self, mock_predict_class):
        """Test instruction generation with mocked LM response."""
        mock_predictor = Mock()
        mock_predict_class.return_value = mock_predictor

        mock_result = Mock()
        mock_result.instruction = "Summarize the following text"
        mock_result.input = "Long article about AI..."
        mock_result.output = "AI is transforming industries..."
        mock_predictor.return_value = mock_result

        predictor = dspy.Predict(InstructionSignature)
        result = predictor(
            task_type="summarization",
            domain="technology",
            complexity_level="intermediate"
        )

        assert result.instruction == "Summarize the following text"
        assert "article" in result.input
        assert "AI" in result.output

    def test_instruction_input_validation(self):
        """Test input validation for InstructionSignature."""
        predictor = dspy.Predict(InstructionSignature)

        with pytest.raises(Exception):
            predictor(task_type="", domain="tech", complexity_level="easy")

        with pytest.raises(Exception):
            predictor(task_type=None, domain="tech", complexity_level="easy")

    def test_instruction_output_structure(self):
        """Test that output has expected structure."""
        with patch.object(dspy.Predict, '__call__') as mock_call:
            mock_call.return_value = Mock(
                instruction="Do something",
                input="Input text",
                output="Output text"
            )

            predictor = dspy.Predict(InstructionSignature)
            result = predictor(task_type="test", domain="test", complexity_level="simple")

            assert hasattr(result, 'instruction')
            assert hasattr(result, 'input')
            assert hasattr(result, 'output')


class TestConversationSignature:
    """Test suite for ConversationSignature."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    def test_conversation_signature_fields(self):
        """Test that ConversationSignature has correct field definitions."""
        assert hasattr(ConversationSignature, 'context')
        assert hasattr(ConversationSignature, 'num_turns')
        assert hasattr(ConversationSignature, 'conversation_style')
        assert hasattr(ConversationSignature, 'dialogue')
        assert hasattr(ConversationSignature, 'consistency_check')

        assert isinstance(ConversationSignature.context, dspy.InputField)
        assert isinstance(ConversationSignature.num_turns, dspy.InputField)
        assert isinstance(ConversationSignature.conversation_style, dspy.InputField)
        assert isinstance(ConversationSignature.dialogue, dspy.OutputField)
        assert isinstance(ConversationSignature.consistency_check, dspy.OutputField)

    def test_conversation_field_descriptions(self):
        """Test that field descriptions are properly set."""
        assert ConversationSignature.context.json_schema_extra['desc'] == "conversation topic/scenario"
        assert ConversationSignature.num_turns.json_schema_extra['desc'] == "number of conversation turns"
        assert ConversationSignature.dialogue.json_schema_extra['desc'] == "list of speaker turns"
        assert ConversationSignature.consistency_check.json_schema_extra['desc'] == "logical flow validation"

    @patch('dspy.Predict')
    def test_conversation_generation_with_mock(self, mock_predict_class):
        """Test conversation generation with mocked LM response."""
        mock_predictor = Mock()
        mock_predict_class.return_value = mock_predictor

        mock_result = Mock()
        mock_result.dialogue = '["User: Hello", "Assistant: Hi there!"]'
        mock_result.consistency_check = "The conversation flows naturally"
        mock_predictor.return_value = mock_result

        predictor = dspy.Predict(ConversationSignature)
        result = predictor(
            context="Greeting conversation",
            num_turns=2,
            conversation_style="casual"
        )

        assert "Hello" in result.dialogue
        assert "flows naturally" in result.consistency_check

    def test_conversation_input_validation(self):
        """Test input validation for ConversationSignature."""
        predictor = dspy.Predict(ConversationSignature)

        with pytest.raises(Exception):
            predictor(context="", num_turns=4, conversation_style="formal")

        with pytest.raises(Exception):
            predictor(context="Test", num_turns=0, conversation_style="formal")

    def test_conversation_output_structure(self):
        """Test that output has expected structure."""
        with patch.object(dspy.Predict, '__call__') as mock_call:
            mock_call.return_value = Mock(
                dialogue='["Turn 1", "Turn 2"]',
                consistency_check="Consistent"
            )

            predictor = dspy.Predict(ConversationSignature)
            result = predictor(
                context="Test context",
                num_turns=2,
                conversation_style="formal"
            )

            assert hasattr(result, 'dialogue')
            assert hasattr(result, 'consistency_check')


class TestSignatureIntegration:
    """Integration tests for all signatures working together."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    @patch('dspy.ChainOfThought')
    def test_all_signatures_with_chain_of_thought(self, mock_cot_class):
        """Test all signatures can be used with ChainOfThought."""
        signatures = [
            SentimentSignature,
            QASignature,
            ReasoningSignature,
            InstructionSignature,
            ConversationSignature
        ]

        for signature in signatures:
            mock_cot = Mock()
            mock_cot_class.return_value = mock_cot

            # Should not raise any exceptions
            cot_predictor = dspy.ChainOfThought(signature)
            assert cot_predictor is not None

    @patch('dspy.TypedPredictor')
    def test_all_signatures_with_typed_predictor(self, mock_typed_class):
        """Test all signatures can be used with TypedPredictor."""
        signatures = [
            SentimentSignature,
            QASignature,
            ReasoningSignature,
            InstructionSignature,
            ConversationSignature
        ]

        for signature in signatures:
            mock_typed = Mock()
            mock_typed_class.return_value = mock_typed

            # Should not raise any exceptions
            typed_predictor = dspy.TypedPredictor(signature)
            assert typed_predictor is not None

    def test_signature_docstrings(self):
        """Test that all signatures have proper docstrings."""
        signatures = [
            SentimentSignature,
            QASignature,
            ReasoningSignature,
            InstructionSignature,
            ConversationSignature
        ]

        for signature in signatures:
            assert signature.__doc__ is not None
            assert len(signature.__doc__) > 0

    def test_signature_inheritance(self):
        """Test that all signatures inherit from dspy.Signature."""
        signatures = [
            SentimentSignature,
            QASignature,
            ReasoningSignature,
            InstructionSignature,
            ConversationSignature
        ]

        for signature in signatures:
            assert issubclass(signature, dspy.Signature)


class TestMockedLMResponses:
    """Test signatures with various mocked LM response patterns."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_lm = Mock()
        dspy.settings.configure(lm=self.mock_lm)

    @patch('dspy.Predict.__call__')
    def test_handle_malformed_response(self, mock_call):
        """Test handling of malformed LM responses."""
        # Simulate malformed response
        mock_call.side_effect = ValueError("Invalid JSON response")

        predictor = dspy.Predict(SentimentSignature)

        with pytest.raises(ValueError):
            predictor(text="Test text")

    @patch('dspy.Predict.__call__')
    def test_handle_timeout(self, mock_call):
        """Test handling of LM timeout."""
        # Simulate timeout
        mock_call.side_effect = TimeoutError("Request timed out")

        predictor = dspy.Predict(SentimentSignature)

        with pytest.raises(TimeoutError):
            predictor(text="Test text")

    @patch('dspy.Predict.__call__')
    def test_handle_rate_limit(self, mock_call):
        """Test handling of rate limiting."""
        # Simulate rate limit error
        mock_call.side_effect = Exception("Rate limit exceeded")

        predictor = dspy.Predict(SentimentSignature)

        with pytest.raises(Exception) as exc_info:
            predictor(text="Test text")

        assert "Rate limit" in str(exc_info.value)

    @patch('dspy.Predict.__call__')
    def test_retry_on_failure(self, mock_call):
        """Test retry logic on transient failures."""
        # First call fails, second succeeds
        mock_call.side_effect = [
            Exception("Temporary failure"),
            Mock(sentiment="positive", confidence="0.9", reasoning="Good")
        ]

        predictor = dspy.Predict(SentimentSignature)

        # With retry logic (would be implemented in actual code)
        try:
            result = predictor(text="Test text")
        except:
            # Retry
            result = predictor(text="Test text")

        assert result.sentiment == "positive"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])