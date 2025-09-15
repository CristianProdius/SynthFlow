import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pytest
import json
from backend.services.tracking.validator import (
    OutputValidator, TaskType, ValidationLevel,
    ValidationError, ValidationResult
)


class TestOutputValidator:

    def setup_method(self):
        self.validator = OutputValidator(ValidationLevel.MODERATE)

    def test_initialization(self):
        assert self.validator.validation_level == ValidationLevel.MODERATE
        assert len(self.validator.validators) == len(TaskType)

    def test_validate_sentiment_valid(self):
        output = {
            "text": "This is a test text",
            "sentiment": "positive",
            "confidence": 0.95,
            "reasoning": "The text contains positive language and expressions"
        }

        result = self.validator.validate(output, TaskType.SENTIMENT)

        assert result.is_valid
        assert result.score > 0.9
        assert len(result.errors) == 0

    def test_validate_sentiment_invalid(self):
        output = {
            "text": "Test",
            "sentiment": "invalid_sentiment",
            "confidence": 1.5,  # Out of range
            # Missing reasoning
        }

        result = self.validator.validate(output, TaskType.SENTIMENT)

        assert not result.is_valid
        assert result.score < 0.8  # Adjusted for moderate validation level
        assert len(result.errors) > 0

    def test_validate_qa_simple_valid(self):
        output = {
            "context": "The sky is blue.",
            "questions": [
                {
                    "question": "What color is the sky?",
                    "answer": "Blue",
                    "relevance_score": 0.9
                }
            ]
        }

        result = self.validator.validate(output, TaskType.QA_SIMPLE)

        assert result.is_valid
        assert result.score > 0.8

    def test_validate_qa_complex_valid(self):
        output = {
            "context": "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
            "questions": [
                {
                    "question": "What is machine learning in relation to AI?",
                    "answer": "A subset of artificial intelligence",
                    "difficulty": "medium",
                    "reasoning_required": True
                }
            ],
            "relevance_scores": [0.95]
        }

        result = self.validator.validate(output, TaskType.QA_COMPLEX)

        assert result.is_valid
        assert result.score > 0.8

    def test_validate_reasoning_valid(self):
        output = {
            "problem": "Calculate 2 + 2 and explain",
            "reasoning_steps": [
                {
                    "step": 1,
                    "explanation": "We need to add two numbers together"
                },
                {
                    "step": 2,
                    "explanation": "Adding 2 and 2 gives us 4"
                }
            ],
            "solution": "4",
            "confidence": 1.0
        }

        result = self.validator.validate(output, TaskType.REASONING)

        assert result.is_valid
        assert result.score > 0.8

    def test_validate_instruction_valid(self):
        output = {
            "task_type": "coding",
            "instruction": "Write a function to calculate the factorial of a number",
            "input": "5",
            "output": "120",
            "metadata": {
                "difficulty": "intermediate",
                "category": "mathematics"
            }
        }

        result = self.validator.validate(output, TaskType.INSTRUCTION)

        assert result.is_valid
        assert result.score > 0.8

    def test_validate_conversation_valid(self):
        output = {
            "context": "A conversation about weather",
            "dialogue": [
                {
                    "speaker": "Alice",
                    "message": "How's the weather today?"
                },
                {
                    "speaker": "Bob",
                    "message": "It's sunny and warm!"
                }
            ],
            "consistency_check": {
                "is_consistent": True,
                "explanation": "The conversation flows naturally and is coherent"
            }
        }

        result = self.validator.validate(output, TaskType.CONVERSATION)

        assert result.is_valid
        assert result.score > 0.8

    def test_validate_json_parse_error(self):
        invalid_json = "{'invalid': json}"

        result = self.validator.validate(invalid_json, TaskType.SENTIMENT)

        assert not result.is_valid
        assert result.score == 0.0
        assert any(e.error_type == "json_parse_error" for e in result.errors)

    def test_validate_missing_required_fields(self):
        output = {
            "text": "Test text"
            # Missing sentiment, confidence, reasoning
        }

        result = self.validator.validate(output, TaskType.SENTIMENT)

        # In moderate mode, missing fields are warnings not errors
        assert len(result.warnings) > 0  # Should have warnings for missing fields

    def test_validate_with_warnings(self):
        output = {
            "text": "Test",
            "sentiment": "positive",
            "confidence": 0.5,
            "reasoning": "Good"  # Too short, should generate warning
        }

        result = self.validator.validate(output, TaskType.SENTIMENT)

        assert len(result.warnings) > 0  # Should have quality warnings

    def test_validation_levels(self):
        output = {
            "text": "Test",
            "sentiment": "positive",
            "confidence": 0.5,
            "reasoning": "Short"
        }

        # Test STRICT level
        strict_validator = OutputValidator(ValidationLevel.STRICT)
        strict_result = strict_validator.validate(output, TaskType.SENTIMENT)

        # Test LENIENT level
        lenient_validator = OutputValidator(ValidationLevel.LENIENT)
        lenient_result = lenient_validator.validate(output, TaskType.SENTIMENT)

        # Strict should be less forgiving
        assert lenient_result.score >= strict_result.score

    def test_validate_batch(self):
        outputs = [
            {
                "text": f"Text {i}",
                "sentiment": "positive",
                "confidence": 0.8,
                "reasoning": f"This is reasoning for text {i}"
            }
            for i in range(3)
        ]

        batch_result = self.validator.validate_batch(outputs, TaskType.SENTIMENT)

        assert batch_result["total"] == 3
        assert batch_result["valid"] == 3
        assert batch_result["average_score"] > 0.8

    def test_format_validation(self):
        output = {
            "text": "Test",
            "sentiment": "positive",
            "confidence": 0.8,
            "reasoning": "Test reasoning",
            "email": "invalid-email",  # Should trigger format warning
            "url": "not-a-url"  # Should trigger format warning
        }

        result = self.validator.validate(output, TaskType.SENTIMENT)

        # Format issues should be warnings
        assert any("format_validation" in w.error_type for w in result.warnings)

    def test_content_quality_validation(self):
        output = {
            "problem": "Solve this",
            "reasoning_steps": [
                {
                    "step": 1,
                    "explanation": "Step 1"  # Too brief
                },
                {
                    "step": 2,
                    "explanation": "Step 2"  # Too brief
                }
            ],
            "solution": "42",
            "confidence": 0.7
        }

        result = self.validator.validate(output, TaskType.REASONING)

        # Should have quality warnings for brief explanations
        assert any("quality_warning" in w.error_type for w in result.warnings)

    def test_custom_schema_validation(self):
        custom_schema = {
            "type": "object",
            "required": ["custom_field"],
            "properties": {
                "custom_field": {"type": "string"}
            }
        }

        output = {"custom_field": "value"}

        result = self.validator.validate(output, TaskType.SENTIMENT, custom_schema)

        # Should validate against custom schema
        assert result.is_valid

    def test_get_schema_for_task(self):
        schema = self.validator.get_schema_for_task(TaskType.SENTIMENT)

        assert "required" in schema
        assert "text" in schema["required"]
        assert "sentiment" in schema["required"]

    def test_add_custom_format_pattern(self):
        self.validator.add_custom_format_pattern(
            "custom_id",
            r'^ID-\d{4}$'
        )

        assert "custom_id" in self.validator.FORMAT_PATTERNS

    def test_export_validation_report(self):
        # Create some validation results
        results = []
        for i in range(5):
            output = {
                "text": f"Text {i}",
                "sentiment": "positive" if i % 2 == 0 else "negative",
                "confidence": 0.8,
                "reasoning": f"Reasoning for text {i}"
            }
            result = self.validator.validate(output, TaskType.SENTIMENT)
            results.append(result)

        report_json = self.validator.export_validation_report(results)
        report = json.loads(report_json)

        assert report["total_validations"] == 5
        assert "summary" in report
        assert "by_task_type" in report
        assert "common_errors" in report
        assert "common_warnings" in report

    def test_validation_result_to_dict(self):
        output = {
            "text": "Test",
            "sentiment": "positive",
            "confidence": 0.8,
            "reasoning": "Test reasoning"
        }

        result = self.validator.validate(output, TaskType.SENTIMENT)
        result_dict = result.to_dict()

        assert "is_valid" in result_dict
        assert "score" in result_dict
        assert "errors" in result_dict
        assert "warnings" in result_dict
        assert "task_type" in result_dict
        assert "timestamp" in result_dict

    def test_dialogue_validation_checks(self):
        # Test with single speaker (should warn)
        output = {
            "context": "A monologue",
            "dialogue": [
                {"speaker": "Alice", "message": "Hello"},
                {"speaker": "Alice", "message": "Still just me"}
            ],
            "consistency_check": {
                "is_consistent": True,
                "explanation": "It's consistent but a monologue"
            }
        }

        result = self.validator.validate(output, TaskType.CONVERSATION)

        assert any("single_speaker" in w.error_type for w in result.warnings)

    def test_step_order_validation(self):
        output = {
            "problem": "Test problem",
            "reasoning_steps": [
                {"step": 2, "explanation": "This step comes first but numbered 2"},
                {"step": 1, "explanation": "This step comes second but numbered 1"}
            ],
            "solution": "Answer",
            "confidence": 0.8
        }

        result = self.validator.validate(output, TaskType.REASONING)

        assert any("step_order" in w.error_type for w in result.warnings)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])