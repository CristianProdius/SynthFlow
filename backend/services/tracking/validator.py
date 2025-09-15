import json
import re
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import jsonschema
from jsonschema import validate, ValidationError, Draft7Validator


class TaskType(Enum):
    SENTIMENT = "sentiment"
    QA_SIMPLE = "qa_simple"
    QA_COMPLEX = "qa_complex"
    REASONING = "reasoning"
    INSTRUCTION = "instruction"
    CONVERSATION = "conversation"


class ValidationLevel(Enum):
    STRICT = "strict"
    MODERATE = "moderate"
    LENIENT = "lenient"


@dataclass
class ValidationError:
    field: str
    error_type: str
    message: str
    severity: str  # "error", "warning", "info"
    expected: Any = None
    actual: Any = None


@dataclass
class ValidationResult:
    is_valid: bool
    score: float  # 0.0 to 1.0
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    task_type: Optional[TaskType] = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_issues(self) -> int:
        return len(self.errors) + len(self.warnings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "score": self.score,
            "errors": [
                {
                    "field": e.field,
                    "type": e.error_type,
                    "message": e.message,
                    "severity": e.severity,
                    "expected": e.expected,
                    "actual": e.actual
                }
                for e in self.errors
            ],
            "warnings": [
                {
                    "field": w.field,
                    "type": w.error_type,
                    "message": w.message,
                    "severity": w.severity,
                    "expected": w.expected,
                    "actual": w.actual
                }
                for w in self.warnings
            ],
            "task_type": self.task_type.value if self.task_type else None,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }


class OutputValidator:

    TASK_SCHEMAS = {
        TaskType.SENTIMENT: {
            "type": "object",
            "required": ["text", "sentiment", "confidence", "reasoning"],
            "properties": {
                "text": {"type": "string", "minLength": 1},
                "sentiment": {
                    "type": "string",
                    "enum": ["positive", "negative", "neutral"]
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0
                },
                "reasoning": {"type": "string", "minLength": 10}
            }
        },
        TaskType.QA_SIMPLE: {
            "type": "object",
            "required": ["context", "questions"],
            "properties": {
                "context": {"type": "string", "minLength": 1},
                "questions": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["question", "answer"],
                        "properties": {
                            "question": {"type": "string", "minLength": 5},
                            "answer": {"type": "string", "minLength": 1},
                            "relevance_score": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0
                            }
                        }
                    }
                }
            }
        },
        TaskType.QA_COMPLEX: {
            "type": "object",
            "required": ["context", "questions", "relevance_scores"],
            "properties": {
                "context": {"type": "string", "minLength": 20},
                "questions": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["question", "answer", "difficulty"],
                        "properties": {
                            "question": {"type": "string", "minLength": 10},
                            "answer": {"type": "string", "minLength": 5},
                            "difficulty": {
                                "type": "string",
                                "enum": ["easy", "medium", "hard"]
                            },
                            "reasoning_required": {"type": "boolean"}
                        }
                    }
                },
                "relevance_scores": {
                    "type": "array",
                    "items": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0
                    }
                }
            }
        },
        TaskType.REASONING: {
            "type": "object",
            "required": ["problem", "reasoning_steps", "solution", "confidence"],
            "properties": {
                "problem": {"type": "string", "minLength": 10},
                "reasoning_steps": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "required": ["step", "explanation"],
                        "properties": {
                            "step": {"type": "integer", "minimum": 1},
                            "explanation": {"type": "string", "minLength": 10},
                            "conclusion": {"type": "string"}
                        }
                    }
                },
                "solution": {"type": "string", "minLength": 1},
                "confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0
                }
            }
        },
        TaskType.INSTRUCTION: {
            "type": "object",
            "required": ["task_type", "instruction", "output"],
            "properties": {
                "task_type": {"type": "string", "minLength": 1},
                "instruction": {"type": "string", "minLength": 10},
                "input": {"type": "string"},
                "output": {"type": "string", "minLength": 1},
                "constraints": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "metadata": {
                    "type": "object",
                    "properties": {
                        "difficulty": {
                            "type": "string",
                            "enum": ["beginner", "intermediate", "advanced"]
                        },
                        "category": {"type": "string"}
                    }
                }
            }
        },
        TaskType.CONVERSATION: {
            "type": "object",
            "required": ["context", "dialogue", "consistency_check"],
            "properties": {
                "context": {"type": "string", "minLength": 10},
                "dialogue": {
                    "type": "array",
                    "minItems": 2,
                    "items": {
                        "type": "object",
                        "required": ["speaker", "message"],
                        "properties": {
                            "speaker": {"type": "string", "minLength": 1},
                            "message": {"type": "string", "minLength": 1},
                            "timestamp": {"type": "string"},
                            "emotion": {
                                "type": "string",
                                "enum": ["neutral", "happy", "sad", "angry", "surprised", "confused"]
                            }
                        }
                    }
                },
                "consistency_check": {
                    "type": "object",
                    "required": ["is_consistent", "explanation"],
                    "properties": {
                        "is_consistent": {"type": "boolean"},
                        "explanation": {"type": "string", "minLength": 10},
                        "issues": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    }
                }
            }
        }
    }

    FORMAT_PATTERNS = {
        "email": r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
        "url": r'^https?://[^\s/$.?#].[^\s]*$',
        "date": r'^\d{4}-\d{2}-\d{2}$',
        "time": r'^\d{2}:\d{2}(:\d{2})?$',
        "uuid": r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        "phone": r'^[\+]?[(]?[0-9]{3}[)]?[-\s\.]?[0-9]{3}[-\s\.]?[0-9]{4,6}$'
    }

    def __init__(self, validation_level: ValidationLevel = ValidationLevel.MODERATE):
        self.validation_level = validation_level
        self.validators = {
            task_type: Draft7Validator(schema)
            for task_type, schema in self.TASK_SCHEMAS.items()
        }

    def validate(
        self,
        output: Union[str, Dict[str, Any]],
        task_type: TaskType,
        custom_schema: Optional[Dict[str, Any]] = None
    ) -> ValidationResult:
        errors = []
        warnings = []

        if isinstance(output, str):
            try:
                output = json.loads(output)
            except json.JSONDecodeError as e:
                errors.append(
                    ValidationError(
                        field="root",
                        error_type="json_parse_error",
                        message=f"Invalid JSON: {str(e)}",
                        severity="error"
                    )
                )
                return ValidationResult(
                    is_valid=False,
                    score=0.0,
                    errors=errors,
                    task_type=task_type
                )

        schema_errors, schema_warnings = self._validate_schema(
            output, task_type, custom_schema
        )
        errors.extend(schema_errors)
        warnings.extend(schema_warnings)

        field_errors, field_warnings = self._validate_fields(output, task_type)
        errors.extend(field_errors)
        warnings.extend(field_warnings)

        format_errors, format_warnings = self._validate_formats(output, task_type)
        errors.extend(format_errors)
        warnings.extend(format_warnings)

        content_errors, content_warnings = self._validate_content_quality(
            output, task_type
        )
        errors.extend(content_errors)
        warnings.extend(content_warnings)

        score = self._calculate_validation_score(errors, warnings)

        is_valid = self._determine_validity(errors, warnings)

        return ValidationResult(
            is_valid=is_valid,
            score=score,
            errors=errors,
            warnings=warnings,
            task_type=task_type,
            metadata={
                "validation_level": self.validation_level.value,
                "total_checks": len(errors) + len(warnings)
            }
        )

    def _validate_schema(
        self,
        output: Dict[str, Any],
        task_type: TaskType,
        custom_schema: Optional[Dict[str, Any]] = None
    ) -> Tuple[List[ValidationError], List[ValidationError]]:
        errors = []
        warnings = []

        schema = custom_schema or self.TASK_SCHEMAS.get(task_type)
        if not schema:
            warnings.append(
                ValidationError(
                    field="schema",
                    error_type="no_schema",
                    message=f"No schema defined for task type: {task_type.value}",
                    severity="warning"
                )
            )
            return errors, warnings

        validator = Draft7Validator(schema) if custom_schema else self.validators[task_type]

        for error in validator.iter_errors(output):
            field_path = ".".join(str(p) for p in error.path) if error.path else "root"

            severity = "error" if self.validation_level == ValidationLevel.STRICT else "warning"

            validation_error = ValidationError(
                field=field_path,
                error_type="schema_validation",
                message=error.message,
                severity=severity,
                expected=error.schema,
                actual=error.instance
            )

            if severity == "error":
                errors.append(validation_error)
            else:
                warnings.append(validation_error)

        return errors, warnings

    def _validate_fields(
        self,
        output: Dict[str, Any],
        task_type: TaskType
    ) -> Tuple[List[ValidationError], List[ValidationError]]:
        errors = []
        warnings = []

        if task_type == TaskType.SENTIMENT:
            if "confidence" in output:
                conf = output["confidence"]
                if not (0 <= conf <= 1):
                    errors.append(
                        ValidationError(
                            field="confidence",
                            error_type="range_error",
                            message=f"Confidence must be between 0 and 1, got {conf}",
                            severity="error",
                            expected="0.0-1.0",
                            actual=conf
                        )
                    )

        elif task_type == TaskType.QA_SIMPLE or task_type == TaskType.QA_COMPLEX:
            if "questions" in output:
                questions = output.get("questions", [])
                if len(questions) == 0:
                    errors.append(
                        ValidationError(
                            field="questions",
                            error_type="empty_array",
                            message="Questions array cannot be empty",
                            severity="error"
                        )
                    )

                for i, q in enumerate(questions):
                    if "question" in q and len(q["question"]) < 5:
                        warnings.append(
                            ValidationError(
                                field=f"questions[{i}].question",
                                error_type="length_warning",
                                message="Question seems too short",
                                severity="warning"
                            )
                        )

        elif task_type == TaskType.REASONING:
            if "reasoning_steps" in output:
                steps = output.get("reasoning_steps", [])
                if len(steps) < 2:
                    errors.append(
                        ValidationError(
                            field="reasoning_steps",
                            error_type="insufficient_steps",
                            message="At least 2 reasoning steps required",
                            severity="error",
                            expected=">=2",
                            actual=len(steps)
                        )
                    )

                step_numbers = [s.get("step", 0) for s in steps if "step" in s]
                if step_numbers != sorted(step_numbers):
                    warnings.append(
                        ValidationError(
                            field="reasoning_steps",
                            error_type="step_order",
                            message="Steps are not in sequential order",
                            severity="warning"
                        )
                    )

        elif task_type == TaskType.CONVERSATION:
            if "dialogue" in output:
                dialogue = output.get("dialogue", [])
                if len(dialogue) < 2:
                    errors.append(
                        ValidationError(
                            field="dialogue",
                            error_type="insufficient_dialogue",
                            message="At least 2 dialogue turns required",
                            severity="error"
                        )
                    )

                speakers = [d.get("speaker", "") for d in dialogue]
                if len(set(speakers)) < 2:
                    warnings.append(
                        ValidationError(
                            field="dialogue",
                            error_type="single_speaker",
                            message="Conversation should have multiple speakers",
                            severity="warning"
                        )
                    )

        return errors, warnings

    def _validate_formats(
        self,
        output: Dict[str, Any],
        task_type: TaskType
    ) -> Tuple[List[ValidationError], List[ValidationError]]:
        errors = []
        warnings = []

        def check_format(value: str, format_type: str, field_path: str):
            if format_type in self.FORMAT_PATTERNS:
                pattern = self.FORMAT_PATTERNS[format_type]
                if not re.match(pattern, value):
                    warnings.append(
                        ValidationError(
                            field=field_path,
                            error_type="format_validation",
                            message=f"Value does not match {format_type} format",
                            severity="warning",
                            expected=format_type,
                            actual=value
                        )
                    )

        def traverse_dict(d: Dict, path: str = ""):
            for key, value in d.items():
                current_path = f"{path}.{key}" if path else key

                if isinstance(value, str):
                    if "email" in key.lower():
                        check_format(value, "email", current_path)
                    elif "url" in key.lower() or "link" in key.lower():
                        check_format(value, "url", current_path)
                    elif "date" in key.lower():
                        check_format(value, "date", current_path)
                    elif "time" in key.lower():
                        check_format(value, "time", current_path)
                    elif "phone" in key.lower():
                        check_format(value, "phone", current_path)

                elif isinstance(value, dict):
                    traverse_dict(value, current_path)
                elif isinstance(value, list):
                    for i, item in enumerate(value):
                        if isinstance(item, dict):
                            traverse_dict(item, f"{current_path}[{i}]")

        traverse_dict(output)

        return errors, warnings

    def _validate_content_quality(
        self,
        output: Dict[str, Any],
        task_type: TaskType
    ) -> Tuple[List[ValidationError], List[ValidationError]]:
        errors = []
        warnings = []

        if task_type == TaskType.SENTIMENT:
            reasoning = output.get("reasoning", "")
            if len(reasoning) < 20:
                warnings.append(
                    ValidationError(
                        field="reasoning",
                        error_type="quality_warning",
                        message="Reasoning seems too brief",
                        severity="warning"
                    )
                )

        elif task_type == TaskType.REASONING:
            solution = output.get("solution", "")
            if len(solution) < 5:
                warnings.append(
                    ValidationError(
                        field="solution",
                        error_type="quality_warning",
                        message="Solution seems too brief",
                        severity="warning"
                    )
                )

            steps = output.get("reasoning_steps", [])
            for i, step in enumerate(steps):
                explanation = step.get("explanation", "")
                if len(explanation) < 20:
                    warnings.append(
                        ValidationError(
                            field=f"reasoning_steps[{i}].explanation",
                            error_type="quality_warning",
                            message="Step explanation seems too brief",
                            severity="warning"
                        )
                    )

        elif task_type == TaskType.INSTRUCTION:
            instruction = output.get("instruction", "")
            if len(instruction) < 20:
                warnings.append(
                    ValidationError(
                        field="instruction",
                        error_type="quality_warning",
                        message="Instruction seems too brief",
                        severity="warning"
                    )
                )

            if len(instruction.split()) < 5:
                warnings.append(
                    ValidationError(
                        field="instruction",
                        error_type="quality_warning",
                        message="Instruction should be more detailed",
                        severity="warning"
                    )
                )

        return errors, warnings

    def _calculate_validation_score(
        self,
        errors: List[ValidationError],
        warnings: List[ValidationError]
    ) -> float:
        if self.validation_level == ValidationLevel.STRICT:
            error_weight = 0.2
            warning_weight = 0.05
        elif self.validation_level == ValidationLevel.MODERATE:
            error_weight = 0.15
            warning_weight = 0.03
        else:  # LENIENT
            error_weight = 0.1
            warning_weight = 0.02

        base_score = 1.0
        score = base_score - (len(errors) * error_weight) - (len(warnings) * warning_weight)

        return max(0.0, min(1.0, score))

    def _determine_validity(
        self,
        errors: List[ValidationError],
        warnings: List[ValidationError]
    ) -> bool:
        if self.validation_level == ValidationLevel.STRICT:
            return len(errors) == 0 and len(warnings) <= 2
        elif self.validation_level == ValidationLevel.MODERATE:
            return len(errors) == 0
        else:  # LENIENT
            critical_errors = [e for e in errors if e.error_type in [
                "json_parse_error", "schema_validation", "empty_array"
            ]]
            return len(critical_errors) == 0

    def validate_batch(
        self,
        outputs: List[Union[str, Dict[str, Any]]],
        task_type: TaskType,
        custom_schema: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        results = []
        for output in outputs:
            result = self.validate(output, task_type, custom_schema)
            results.append(result)

        valid_count = sum(1 for r in results if r.is_valid)
        avg_score = sum(r.score for r in results) / len(results) if results else 0

        return {
            "total": len(results),
            "valid": valid_count,
            "invalid": len(results) - valid_count,
            "average_score": avg_score,
            "results": [r.to_dict() for r in results],
            "summary": {
                "total_errors": sum(len(r.errors) for r in results),
                "total_warnings": sum(len(r.warnings) for r in results),
                "validation_rate": valid_count / len(results) if results else 0
            }
        }

    def get_schema_for_task(self, task_type: TaskType) -> Dict[str, Any]:
        return self.TASK_SCHEMAS.get(task_type, {})

    def set_validation_level(self, level: ValidationLevel):
        self.validation_level = level

    def add_custom_format_pattern(self, name: str, pattern: str):
        self.FORMAT_PATTERNS[name] = pattern

    def export_validation_report(
        self,
        results: List[ValidationResult],
        filepath: Optional[str] = None
    ) -> str:
        report = {
            "generated_at": datetime.now().isoformat(),
            "validation_level": self.validation_level.value,
            "total_validations": len(results),
            "summary": {
                "valid": sum(1 for r in results if r.is_valid),
                "invalid": sum(1 for r in results if not r.is_valid),
                "average_score": sum(r.score for r in results) / len(results) if results else 0
            },
            "by_task_type": {},
            "common_errors": {},
            "common_warnings": {}
        }

        for task_type in TaskType:
            task_results = [r for r in results if r.task_type == task_type]
            if task_results:
                report["by_task_type"][task_type.value] = {
                    "count": len(task_results),
                    "valid": sum(1 for r in task_results if r.is_valid),
                    "average_score": sum(r.score for r in task_results) / len(task_results)
                }

        error_counts = {}
        warning_counts = {}
        for result in results:
            for error in result.errors:
                key = f"{error.error_type}:{error.field}"
                error_counts[key] = error_counts.get(key, 0) + 1
            for warning in result.warnings:
                key = f"{warning.error_type}:{warning.field}"
                warning_counts[key] = warning_counts.get(key, 0) + 1

        report["common_errors"] = dict(sorted(
            error_counts.items(), key=lambda x: x[1], reverse=True
        )[:10])
        report["common_warnings"] = dict(sorted(
            warning_counts.items(), key=lambda x: x[1], reverse=True
        )[:10])

        json_report = json.dumps(report, indent=2)

        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_report)

        return json_report