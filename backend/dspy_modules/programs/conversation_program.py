"""
DSPy Conversation Generation Program using ConversationSignature.

This module implements multi-turn dialogue generation using DSPy's Predict module
with comprehensive consistency checking and validation logic.
"""

import os
import re
import time
import logging
from typing import Dict, Any, Optional, List, Tuple, Set
from dataclasses import dataclass, asdict
from collections import defaultdict
import dspy
from dspy import Predict, ChainOfThought, Module
from difflib import SequenceMatcher

# Import our signatures
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from backend.dspy_modules.signatures.conversation import (
    ConversationSignature,
    StructuredConversationSignature,
    CustomerServiceConversation,
    DebateConversation,
    TutoringConversation,
    DialogueTurn,
    ConsistencyCheck,
    Conversation
)

logger = logging.getLogger(__name__)


@dataclass
class ConversationProgramOutput:
    """Structured output for conversation generation."""
    dialogue: List[str]
    detailed_turns: List[Dict[str, Any]]
    consistency_check: Dict[str, Any]
    topic: str
    participants: List[str]
    conversation_type: str
    total_turns: int
    latency_ms: float
    tokens_used: int
    cost_usd: float
    model_used: str
    dspy_method: str
    validation_summary: Dict[str, Any]


@dataclass
class ConsistencyMetrics:
    """Detailed consistency metrics for conversation."""
    speaker_consistency: Dict[str, float]
    topic_adherence: float
    logical_flow_score: float
    turn_coherence: List[float]
    response_relevance: float
    emotional_consistency: float
    factual_consistency: float
    overall_score: float
    issues: List[str]
    suggestions: List[str]


class ConversationProgram(Module):
    """
    DSPy program for conversation generation with consistency checking.

    This program generates coherent multi-turn dialogues and validates
    their consistency across multiple dimensions.
    """

    def __init__(
        self,
        use_chain_of_thought: bool = False,
        signature_type: str = "general",  # general, customer_service, debate, tutoring
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1500,
        strict_consistency: bool = True
    ):
        """
        Initialize the conversation generation program.

        Args:
            use_chain_of_thought: Whether to use ChainOfThought
            signature_type: Type of conversation signature
            model: Model name (if None, uses configured default)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            strict_consistency: Whether to enforce strict consistency checks
        """
        super().__init__()

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_chain_of_thought = use_chain_of_thought
        self.strict_consistency = strict_consistency

        # Select signature based on type
        signature_map = {
            "general": ConversationSignature,
            "structured": StructuredConversationSignature,
            "customer_service": CustomerServiceConversation,
            "debate": DebateConversation,
            "tutoring": TutoringConversation
        }
        signature = signature_map.get(signature_type, ConversationSignature)
        self.signature_type = signature_type

        # Initialize DSPy module
        if use_chain_of_thought:
            self.predictor = ChainOfThought(signature)
            self.dspy_method = "ChainOfThought"
        else:
            self.predictor = Predict(signature)
            self.dspy_method = "Predict"

        # Track usage
        self.last_usage = {}

        # Consistency thresholds
        self.consistency_thresholds = {
            "speaker_consistency": 0.7,
            "topic_adherence": 0.6,
            "logical_flow": 0.6,
            "turn_coherence": 0.5,
            "overall": 0.6
        }

    def forward(
        self,
        context: str,
        num_turns: int = 6,
        speakers: Optional[str] = None,
        conversation_style: Optional[str] = None
    ) -> dspy.Prediction:
        """
        Forward pass through the conversation predictor.

        Args:
            context: Topic or scenario for conversation
            num_turns: Number of conversation turns
            speakers: Optional speaker names
            conversation_style: Optional conversation style

        Returns:
            dspy.Prediction with conversation results
        """
        # Build inputs - always include all fields to avoid DSPy warnings
        inputs = {
            "context": context,
            "num_turns": num_turns,
            "speakers": speakers,  # Include even if None
            "conversation_style": conversation_style  # Include even if None
        }

        # Call predictor
        prediction = self.predictor(**inputs)

        # Store usage if available
        if hasattr(prediction, '_usage'):
            self.last_usage = prediction._usage

        return prediction

    def _parse_dialogue(
        self,
        dialogue_data: Any,
        expected_speakers: Optional[List[str]] = None
    ) -> Tuple[List[str], List[DialogueTurn]]:
        """
        Parse dialogue from various formats.

        Args:
            dialogue_data: Dialogue data (list or string)
            expected_speakers: Optional expected speaker names

        Returns:
            Tuple of (simple dialogue list, detailed turns)
        """
        simple_dialogue = []
        detailed_turns = []

        # Handle list of strings
        if isinstance(dialogue_data, list):
            for i, turn in enumerate(dialogue_data):
                if isinstance(turn, str):
                    # Parse "Speaker: message" format
                    match = re.match(r'^([^:]+):\s*(.+)$', turn)
                    if match:
                        speaker, message = match.groups()
                        simple_dialogue.append(turn)
                        detailed_turns.append(DialogueTurn(
                            speaker=speaker.strip(),
                            message=message.strip(),
                            turn_number=i + 1
                        ))
                    else:
                        # Assume alternating speakers if no format
                        speaker = f"Speaker{(i % 2) + 1}"
                        simple_dialogue.append(f"{speaker}: {turn}")
                        detailed_turns.append(DialogueTurn(
                            speaker=speaker,
                            message=turn,
                            turn_number=i + 1
                        ))

        # Handle string format
        elif isinstance(dialogue_data, str):
            # Split by newlines and parse each turn
            lines = dialogue_data.strip().split('\n')
            for i, line in enumerate(lines):
                if not line.strip():
                    continue

                match = re.match(r'^([^:]+):\s*(.+)$', line)
                if match:
                    speaker, message = match.groups()
                    simple_dialogue.append(line)
                    detailed_turns.append(DialogueTurn(
                        speaker=speaker.strip(),
                        message=message.strip(),
                        turn_number=len(detailed_turns) + 1
                    ))

        # Validate speakers if expected list provided
        if expected_speakers and detailed_turns:
            for turn in detailed_turns:
                if turn.speaker not in expected_speakers:
                    # Try fuzzy matching
                    best_match = self._find_best_speaker_match(
                        turn.speaker,
                        expected_speakers
                    )
                    if best_match:
                        turn.speaker = best_match

        return simple_dialogue, detailed_turns

    def _find_best_speaker_match(
        self,
        speaker: str,
        expected_speakers: List[str]
    ) -> Optional[str]:
        """
        Find best matching speaker name using fuzzy matching.

        Args:
            speaker: Speaker name to match
            expected_speakers: List of expected speakers

        Returns:
            Best matching speaker or None
        """
        best_match = None
        best_score = 0.6  # Minimum threshold

        for expected in expected_speakers:
            score = SequenceMatcher(
                None,
                speaker.lower(),
                expected.lower()
            ).ratio()

            if score > best_score:
                best_score = score
                best_match = expected

        return best_match

    def _check_speaker_consistency(
        self,
        turns: List[DialogueTurn]
    ) -> Tuple[Dict[str, float], List[str]]:
        """
        Check consistency of each speaker's language and style.

        Args:
            turns: List of dialogue turns

        Returns:
            Tuple of (speaker consistency scores, issues found)
        """
        speaker_turns = defaultdict(list)
        speaker_consistency = {}
        issues = []

        # Group turns by speaker
        for turn in turns:
            speaker_turns[turn.speaker].append(turn.message)

        # Analyze each speaker's consistency
        for speaker, messages in speaker_turns.items():
            if len(messages) < 2:
                speaker_consistency[speaker] = 1.0
                continue

            # Check vocabulary consistency
            vocab_sets = [set(msg.lower().split()) for msg in messages]
            common_vocab = vocab_sets[0]
            for vocab in vocab_sets[1:]:
                common_vocab = common_vocab.intersection(vocab)

            vocab_consistency = len(common_vocab) / max(
                min(len(v) for v in vocab_sets), 1
            )

            # Check message length consistency
            lengths = [len(msg) for msg in messages]
            avg_length = sum(lengths) / len(lengths)
            length_variance = sum((l - avg_length) ** 2 for l in lengths) / len(lengths)
            length_consistency = 1.0 / (1.0 + length_variance / (avg_length ** 2))

            # Check style consistency (punctuation, capitalization)
            styles = []
            for msg in messages:
                style_features = {
                    "has_question": "?" in msg,
                    "has_exclamation": "!" in msg,
                    "starts_capital": msg[0].isupper() if msg else False,
                    "formal": any(word in msg.lower() for word in ["please", "thank you", "sir", "ma'am"])
                }
                styles.append(style_features)

            # Calculate style similarity
            style_consistency = 0
            for i in range(len(styles) - 1):
                matches = sum(1 for k in styles[i] if styles[i][k] == styles[i + 1][k])
                style_consistency += matches / len(styles[i])
            style_consistency = style_consistency / max(len(styles) - 1, 1)

            # Overall speaker consistency
            consistency = (vocab_consistency * 0.3 +
                         length_consistency * 0.3 +
                         style_consistency * 0.4)

            speaker_consistency[speaker] = min(1.0, consistency)

            if consistency < 0.5:
                issues.append(f"Speaker '{speaker}' shows inconsistent style/vocabulary")

        return speaker_consistency, issues

    def _check_topic_adherence(
        self,
        turns: List[DialogueTurn],
        context: str
    ) -> Tuple[float, List[str]]:
        """
        Check how well the conversation stays on topic.

        Args:
            turns: List of dialogue turns
            context: Original context/topic

        Returns:
            Tuple of (topic adherence score, issues found)
        """
        context_words = set(context.lower().split())
        turn_relevance = []
        issues = []

        for turn in turns:
            turn_words = set(turn.message.lower().split())
            overlap = len(context_words.intersection(turn_words))
            relevance = overlap / max(len(context_words), 1)
            turn_relevance.append(relevance)

        # Calculate overall topic adherence
        if turn_relevance:
            avg_relevance = sum(turn_relevance) / len(turn_relevance)

            # Check for topic drift
            if len(turn_relevance) > 3:
                early_relevance = sum(turn_relevance[:3]) / 3
                late_relevance = sum(turn_relevance[-3:]) / 3
                drift = early_relevance - late_relevance

                if drift > 0.3:
                    issues.append(f"Significant topic drift detected ({drift:.2f})")
        else:
            avg_relevance = 0.0
            issues.append("No turns to evaluate topic adherence")

        return avg_relevance, issues

    def _check_logical_flow(
        self,
        turns: List[DialogueTurn]
    ) -> Tuple[float, List[float], List[str]]:
        """
        Check logical flow and coherence between turns.

        Args:
            turns: List of dialogue turns

        Returns:
            Tuple of (overall flow score, turn coherence scores, issues)
        """
        coherence_scores = []
        issues = []

        for i in range(1, len(turns)):
            prev_turn = turns[i - 1]
            curr_turn = turns[i]

            # Check speaker alternation
            if prev_turn.speaker == curr_turn.speaker:
                issues.append(f"Same speaker consecutive turns at {i}-{i+1}")
                coherence_scores.append(0.5)
                continue

            # Check response relevance
            prev_words = set(prev_turn.message.lower().split())
            curr_words = set(curr_turn.message.lower().split())

            # Look for connections
            word_overlap = len(prev_words.intersection(curr_words))
            word_relevance = word_overlap / max(min(len(prev_words), len(curr_words)), 1)

            # Check for question-answer pattern
            is_question_answer = "?" in prev_turn.message and "?" not in curr_turn.message

            # Check for acknowledgment patterns
            acknowledgments = ["yes", "no", "okay", "sure", "right", "indeed", "agree", "understand"]
            has_acknowledgment = any(ack in curr_turn.message.lower() for ack in acknowledgments)

            # Calculate coherence score
            coherence = word_relevance * 0.5
            if is_question_answer:
                coherence += 0.3
            if has_acknowledgment:
                coherence += 0.2

            coherence_scores.append(min(1.0, coherence))

            if coherence < 0.3:
                issues.append(f"Low coherence between turns {i} and {i+1}")

        # Calculate overall flow score
        if coherence_scores:
            flow_score = sum(coherence_scores) / len(coherence_scores)
        else:
            flow_score = 0.5

        return flow_score, coherence_scores, issues

    def _check_response_relevance(
        self,
        turns: List[DialogueTurn]
    ) -> float:
        """
        Check if responses are relevant to previous messages.

        Args:
            turns: List of dialogue turns

        Returns:
            Response relevance score
        """
        if len(turns) < 2:
            return 1.0

        relevance_scores = []

        for i in range(1, len(turns)):
            prev_msg = turns[i - 1].message.lower()
            curr_msg = turns[i].message.lower()

            # Check for direct references
            references = ["that", "this", "it", "they", "those", "these"]
            has_reference = any(ref in curr_msg.split() for ref in references)

            # Check for topic continuation
            prev_nouns = set(word for word in prev_msg.split() if len(word) > 3)
            curr_nouns = set(word for word in curr_msg.split() if len(word) > 3)
            noun_overlap = len(prev_nouns.intersection(curr_nouns))

            # Calculate relevance
            relevance = 0.5  # Base score
            if has_reference:
                relevance += 0.25
            if noun_overlap > 0:
                relevance += min(0.25, noun_overlap * 0.1)

            relevance_scores.append(relevance)

        return sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.5

    def _perform_consistency_check(
        self,
        turns: List[DialogueTurn],
        context: str
    ) -> ConsistencyMetrics:
        """
        Perform comprehensive consistency checking.

        Args:
            turns: List of dialogue turns
            context: Original context

        Returns:
            ConsistencyMetrics with all checks
        """
        all_issues = []
        suggestions = []

        # 1. Speaker consistency
        speaker_consistency, speaker_issues = self._check_speaker_consistency(turns)
        all_issues.extend(speaker_issues)

        # 2. Topic adherence
        topic_adherence, topic_issues = self._check_topic_adherence(turns, context)
        all_issues.extend(topic_issues)

        # 3. Logical flow
        logical_flow, turn_coherence, flow_issues = self._check_logical_flow(turns)
        all_issues.extend(flow_issues)

        # 4. Response relevance
        response_relevance = self._check_response_relevance(turns)

        # 5. Emotional consistency (simplified check)
        emotional_consistency = 1.0
        for speaker, consistency in speaker_consistency.items():
            if consistency < 0.6:
                emotional_consistency *= 0.9

        # 6. Factual consistency (check for contradictions)
        factual_consistency = 1.0
        facts = {}
        for turn in turns:
            # Simple fact extraction (numbers, names, etc.)
            numbers = re.findall(r'\b\d+\b', turn.message)
            for num in numbers:
                if num in facts and facts[num] != turn.speaker:
                    # Same number mentioned by different speakers - potential issue
                    factual_consistency *= 0.95

        # Calculate overall score
        weights = {
            "speaker": 0.2,
            "topic": 0.2,
            "flow": 0.25,
            "relevance": 0.15,
            "emotional": 0.1,
            "factual": 0.1
        }

        overall_score = (
            weights["speaker"] * (sum(speaker_consistency.values()) / max(len(speaker_consistency), 1)) +
            weights["topic"] * topic_adherence +
            weights["flow"] * logical_flow +
            weights["relevance"] * response_relevance +
            weights["emotional"] * emotional_consistency +
            weights["factual"] * factual_consistency
        )

        # Generate suggestions
        if overall_score < 0.7:
            if topic_adherence < 0.6:
                suggestions.append("Improve topic relevance in responses")
            if logical_flow < 0.6:
                suggestions.append("Enhance logical connections between turns")
            if response_relevance < 0.6:
                suggestions.append("Make responses more directly relevant to previous turns")

        return ConsistencyMetrics(
            speaker_consistency=speaker_consistency,
            topic_adherence=topic_adherence,
            logical_flow_score=logical_flow,
            turn_coherence=turn_coherence,
            response_relevance=response_relevance,
            emotional_consistency=emotional_consistency,
            factual_consistency=factual_consistency,
            overall_score=overall_score,
            issues=all_issues,
            suggestions=suggestions
        )

    def run(
        self,
        context: str,
        num_turns: int = 6,
        speakers: Optional[List[str]] = None,
        conversation_style: Optional[str] = None,
        return_structured: bool = True
    ) -> Dict[str, Any]:
        """
        Run conversation generation with consistency checking.

        Args:
            context: Topic or scenario for conversation
            num_turns: Number of conversation turns
            speakers: Optional list of speaker names
            conversation_style: Optional conversation style
            return_structured: Whether to return structured output

        Returns:
            Structured conversation results with consistency metrics
        """
        start_time = time.time()

        try:
            # Format speakers for prediction
            speakers_str = ", ".join(speakers) if speakers else None

            # Run prediction - call predictor directly to avoid forward() warning
            # Always include all fields to avoid DSPy warnings
            inputs = {
                "context": context,
                "num_turns": num_turns,
                "speakers": speakers_str,  # Include even if None
                "conversation_style": conversation_style  # Include even if None
            }

            prediction = self.predictor(**inputs)

            # Extract outputs
            dialogue_raw = getattr(prediction, 'dialogue', [])
            consistency_check_raw = getattr(prediction, 'consistency_check', '')

            # Parse dialogue
            simple_dialogue, detailed_turns = self._parse_dialogue(
                dialogue_raw,
                expected_speakers=speakers
            )

            # Perform comprehensive consistency checking
            consistency_metrics = self._perform_consistency_check(
                detailed_turns,
                context
            )

            # Determine if conversation passes consistency requirements
            passes_strict = (
                consistency_metrics.overall_score >= self.consistency_thresholds["overall"] and
                consistency_metrics.topic_adherence >= self.consistency_thresholds["topic_adherence"] and
                consistency_metrics.logical_flow_score >= self.consistency_thresholds["logical_flow"]
            )

            validation_summary = {
                "passes_strict_check": passes_strict if self.strict_consistency else True,
                "overall_quality": "high" if consistency_metrics.overall_score > 0.8 else
                                 "medium" if consistency_metrics.overall_score > 0.6 else "low",
                "main_issues": consistency_metrics.issues[:3],
                "improvement_suggestions": consistency_metrics.suggestions
            }

            # Extract participants
            participants = list(set(turn.speaker for turn in detailed_turns))

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            tokens_used = self.last_usage.get('total_tokens', 500)
            cost_usd = self._calculate_cost(tokens_used)

            # Convert detailed turns to dicts
            detailed_turns_dicts = [
                {
                    "speaker": turn.speaker,
                    "message": turn.message,
                    "turn_number": turn.turn_number,
                    "intent": turn.intent,
                    "emotion": turn.emotion
                }
                for turn in detailed_turns
            ]

            # Create output
            output = ConversationProgramOutput(
                dialogue=simple_dialogue,
                detailed_turns=detailed_turns_dicts,
                consistency_check=asdict(consistency_metrics),
                topic=context,
                participants=participants,
                conversation_type=conversation_style or "general",
                total_turns=len(simple_dialogue),
                latency_ms=latency_ms,
                tokens_used=tokens_used,
                cost_usd=cost_usd,
                model_used=self.model or "default",
                dspy_method=self.dspy_method,
                validation_summary=validation_summary
            )

            if return_structured:
                return asdict(output)
            else:
                return output

        except Exception as e:
            logger.error(f"Conversation generation failed: {e}")
            # Return error output
            return {
                "dialogue": [],
                "detailed_turns": [],
                "consistency_check": {
                    "overall_score": 0.0,
                    "issues": [str(e)]
                },
                "topic": context,
                "participants": speakers or [],
                "conversation_type": conversation_style or "general",
                "total_turns": 0,
                "latency_ms": (time.time() - start_time) * 1000,
                "tokens_used": 0,
                "cost_usd": 0.0,
                "model_used": self.model or "default",
                "dspy_method": self.dspy_method,
                "validation_summary": {
                    "passes_strict_check": False,
                    "overall_quality": "failed",
                    "main_issues": [str(e)],
                    "improvement_suggestions": []
                },
                "error": str(e)
            }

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


class ConfiguredConversationProgram:
    """
    Factory class for creating configured conversation programs with Together.ai.
    """

    @staticmethod
    def create_with_together(
        api_key: Optional[str] = None,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.7,
        max_tokens: int = 1500,
        use_chain_of_thought: bool = False,
        signature_type: str = "general",
        strict_consistency: bool = True
    ) -> ConversationProgram:
        """
        Create a conversation program configured with Together.ai.

        Args:
            api_key: Together.ai API key
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            use_chain_of_thought: Whether to use ChainOfThought
            signature_type: Type of conversation signature
            strict_consistency: Whether to enforce strict consistency

        Returns:
            Configured ConversationProgram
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
        return ConversationProgram(
            use_chain_of_thought=use_chain_of_thought,
            signature_type=signature_type,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            strict_consistency=strict_consistency
        )


# Example usage and testing
def main():
    """Example usage of the conversation program."""
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 60)
    print("DSPy Conversation Generation Program")
    print("=" * 60)

    # Create program with Together.ai
    program = ConfiguredConversationProgram.create_with_together(
        use_chain_of_thought=False,
        signature_type="general",
        strict_consistency=True
    )

    # Test 1: General conversation
    print("\n1. General Conversation with Consistency Check")
    print("-" * 40)

    result = program.run(
        context="Planning a surprise birthday party for a friend",
        num_turns=6,
        speakers=["Alice", "Bob"],
        conversation_style="casual"
    )

    print(f"Topic: {result['topic']}")
    print(f"Participants: {', '.join(result['participants'])}")
    print(f"Total turns: {result['total_turns']}")

    print("\nDialogue:")
    for turn in result['dialogue'][:4]:
        print(f"  {turn}")

    print("\nConsistency Metrics:")
    consistency = result['consistency_check']
    print(f"  Overall score: {consistency['overall_score']:.2f}")
    print(f"  Topic adherence: {consistency['topic_adherence']:.2f}")
    print(f"  Logical flow: {consistency['logical_flow_score']:.2f}")
    print(f"  Response relevance: {consistency['response_relevance']:.2f}")

    if consistency['issues']:
        print(f"\nIssues detected:")
        for issue in consistency['issues'][:3]:
            print(f"  - {issue}")

    validation = result['validation_summary']
    print(f"\nValidation Summary:")
    print(f"  Passes strict check: {validation['passes_strict_check']}")
    print(f"  Overall quality: {validation['overall_quality']}")

    if validation['improvement_suggestions']:
        print(f"  Suggestions:")
        for suggestion in validation['improvement_suggestions']:
            print(f"    - {suggestion}")

    print(f"\nMethod: {result['dspy_method']}")
    print(f"Latency: {result['latency_ms']:.2f}ms")
    print(f"Cost: ${result['cost_usd']:.6f}")

    # Test 2: Customer service conversation
    print("\n2. Customer Service Conversation")
    print("-" * 40)

    cs_program = ConfiguredConversationProgram.create_with_together(
        signature_type="customer_service"
    )

    cs_result = program.run(
        context="Customer wants to return a defective product purchased online",
        num_turns=4,
        speakers=["Customer", "Agent"],
        conversation_style="formal"
    )

    print(f"Generated {cs_result['total_turns']} turns")
    print(f"Quality: {cs_result['validation_summary']['overall_quality']}")

    # Show speaker consistency
    speaker_consistency = cs_result['consistency_check']['speaker_consistency']
    print("\nSpeaker Consistency:")
    for speaker, score in speaker_consistency.items():
        print(f"  {speaker}: {score:.2f}")


if __name__ == "__main__":
    main()