"""
Baseline conversation generation using direct Together.ai API calls.

This module implements multi-turn dialogue generation using manual prompt
engineering without DSPy framework, for comparison purposes.
"""

import json
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import asyncio
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
import logging
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)


@dataclass
class DialogueTurn:
    """Single turn in a conversation."""
    speaker: str
    message: str
    turn_number: int
    intent: Optional[str] = None  # question, answer, clarification, etc.
    emotion: Optional[str] = None  # neutral, curious, frustrated, etc.
    references_turn: Optional[int] = None  # Which turn this responds to

    def to_string(self) -> str:
        """Convert to simple string format."""
        return f"{self.speaker}: {self.message}"


@dataclass
class ConsistencyCheck:
    """Results of conversation consistency validation."""
    is_consistent: bool
    coherence_score: float  # 0.0 to 1.0
    issues_found: List[str]
    topic_drift: float  # 0.0 to 1.0
    speaker_consistency: Dict[str, bool]
    logical_flow_score: float  # 0.0 to 1.0
    details: str
    overall_score: float = 0.5  # Overall consistency score (0.0 to 1.0)


@dataclass
class ConversationResult:
    """Result of conversation generation."""
    dialogue: List[str]  # Simple format: ["Speaker: message", ...]
    detailed_turns: List[DialogueTurn]
    consistency_check: ConsistencyCheck
    topic: str
    participants: List[str]
    conversation_type: str
    raw_response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    parsing_errors: List[str] = field(default_factory=list)


class BaselineConversationGenerator:
    """
    Baseline conversation generator using manual prompt engineering.

    This implementation uses carefully crafted prompts to generate coherent
    multi-turn dialogues without DSPy's automatic optimization.
    """

    # Main conversation generation prompt
    CONVERSATION_PROMPT = """Generate a natural {num_turns}-turn conversation about: {context}

Participants: {speakers}
Style: {conversation_style}

Requirements:
1. Each speaker must maintain consistent personality and knowledge throughout
2. The conversation must flow logically from one turn to the next
3. Each turn should be a natural response to previous turns
4. Speakers should stay on topic while allowing natural progression
5. Include appropriate turn-taking and acknowledgments

Format each turn as:
{speaker_name}: [message]

Generate the conversation now:"""

    # Structured conversation prompt with metadata
    STRUCTURED_PROMPT = """Create a {num_turns}-turn {conversation_style} conversation.

Topic: {context}
Speakers: {speakers_desc}

For each turn, provide:
- Speaker name
- Their message
- Intent (question/answer/statement/clarification/agreement/disagreement)
- Emotional tone (neutral/curious/excited/concerned/frustrated)

Return as JSON array:
[
  {{
    "turn": 1,
    "speaker": "name",
    "message": "what they say",
    "intent": "intent type",
    "emotion": "emotional tone"
  }}
]

Ensure logical flow and consistency."""

    # Style-specific prompts
    STYLE_PROMPTS = {
        "casual": "Keep the tone friendly and informal. Use everyday language.",
        "formal": "Maintain professional language and proper etiquette.",
        "technical": "Use domain-specific terminology accurately. Be precise.",
        "educational": "One speaker teaches, the other learns. Include explanations.",
        "debate": "Present opposing viewpoints respectfully. Use evidence.",
        "customer_support": "Agent should be helpful and professional. Customer has an issue to resolve.",
    }

    # Conversation continuation prompt
    CONTINUATION_PROMPT = """Continue this conversation for {num_additional_turns} more turns:

Previous conversation:
{previous_dialogue}

Requirements:
1. Maintain the same speakers and their personalities
2. Continue the topic naturally
3. Reference previous points when relevant
4. Keep the same conversation style

Continue the conversation:"""

    def __init__(
        self,
        api_key: str,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.7,
        max_tokens: int = 1500,
        api_base: str = "https://api.together.xyz/v1"
    ):
        """
        Initialize the baseline conversation generator.

        Args:
            api_key: Together.ai API key
            model: Model to use for generation
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            api_base: Together.ai API base URL
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base

        # Cost tracking
        self.cost_per_million = {
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
            "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
        }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def _call_together_api(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        """
        Make a direct API call to Together.ai.

        Args:
            prompt: The complete prompt to send

        Returns:
            Tuple of (response text, usage statistics)
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        start_time = time.time()

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30.0
            )
            response.raise_for_status()

        latency_ms = (time.time() - start_time) * 1000
        result = response.json()

        text = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})

        stats = {
            "latency_ms": latency_ms,
            "tokens_used": usage.get("total_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }

        return text, stats

    def _parse_dialogue_response(
        self,
        response: str,
        expected_speakers: Optional[List[str]] = None
    ) -> Tuple[List[str], List[DialogueTurn], List[str]]:
        """
        Parse dialogue from response.

        Args:
            response: Raw LLM response
            expected_speakers: Optional list of expected speaker names

        Returns:
            Tuple of (simple dialogue list, detailed turns, errors)
        """
        dialogue = []
        detailed_turns = []
        errors = []

        # Try JSON parsing first
        try:
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                for i, item in enumerate(data):
                    turn = DialogueTurn(
                        speaker=item.get("speaker", f"Speaker{i%2+1}"),
                        message=item.get("message", ""),
                        turn_number=item.get("turn", i+1),
                        intent=item.get("intent"),
                        emotion=item.get("emotion"),
                        references_turn=item.get("references")
                    )
                    detailed_turns.append(turn)
                    dialogue.append(turn.to_string())
                return dialogue, detailed_turns, errors
        except (json.JSONDecodeError, KeyError) as e:
            errors.append(f"JSON parsing failed: {e}")

        # Fall back to text parsing
        # Pattern: "Speaker: message"
        pattern = re.compile(r'^([^:]+):\s*(.+?)(?=^[^:]+:|$)', re.MULTILINE | re.DOTALL)
        matches = pattern.findall(response)

        if not matches:
            # Try alternative patterns
            alt_pattern = re.compile(r'([A-Z][^:]+):\s*([^\n]+)', re.MULTILINE)
            matches = alt_pattern.findall(response)

        for i, (speaker, message) in enumerate(matches):
            speaker = speaker.strip()
            message = message.strip()

            # Validate speaker if expected list provided
            if expected_speakers and speaker not in expected_speakers:
                # Try to match to closest expected speaker
                best_match = None
                best_score = 0
                for expected in expected_speakers:
                    score = SequenceMatcher(None, speaker.lower(), expected.lower()).ratio()
                    if score > best_score:
                        best_score = score
                        best_match = expected
                if best_score > 0.6:  # Threshold for matching
                    speaker = best_match

            turn = DialogueTurn(
                speaker=speaker,
                message=message,
                turn_number=i+1,
                intent=None,
                emotion=None
            )
            detailed_turns.append(turn)
            dialogue.append(turn.to_string())

        if not dialogue:
            errors.append("No dialogue turns could be extracted")

        return dialogue, detailed_turns, errors

    def _check_consistency(
        self,
        dialogue: List[str],
        detailed_turns: List[DialogueTurn],
        context: str
    ) -> ConsistencyCheck:
        """
        Check conversation consistency and logical flow.

        Args:
            dialogue: List of dialogue strings
            detailed_turns: List of detailed turn objects
            context: Original conversation context

        Returns:
            ConsistencyCheck with validation results
        """
        issues = []

        # Check if dialogue exists
        if not dialogue:
            return ConsistencyCheck(
                is_consistent=False,
                coherence_score=0.0,
                issues_found=["No dialogue generated"],
                topic_drift=1.0,
                speaker_consistency={},
                logical_flow_score=0.0,
                details="Empty conversation",
                overall_score=0.0
            )

        # 1. Check speaker consistency
        speakers = {}
        for turn in detailed_turns:
            if turn.speaker not in speakers:
                speakers[turn.speaker] = []
            speakers[turn.speaker].append(turn.message)

        speaker_consistency = {}
        for speaker, messages in speakers.items():
            # Check if speaker maintains consistent style
            if len(messages) > 1:
                # Simple check: vocabulary consistency
                vocab_sets = [set(msg.lower().split()) for msg in messages]
                common_vocab = vocab_sets[0]
                for vocab in vocab_sets[1:]:
                    common_vocab = common_vocab.intersection(vocab)
                consistency = len(common_vocab) > 0
                speaker_consistency[speaker] = consistency
            else:
                speaker_consistency[speaker] = True

        # 2. Check topic drift
        context_words = set(context.lower().split())
        dialogue_text = " ".join(dialogue).lower()
        dialogue_words = set(dialogue_text.split())

        topic_overlap = len(context_words.intersection(dialogue_words)) / max(len(context_words), 1)
        topic_drift = 1.0 - min(1.0, topic_overlap * 2)  # Scale appropriately

        # 3. Check logical flow
        flow_score = 1.0
        for i in range(1, len(detailed_turns)):
            prev_turn = detailed_turns[i-1]
            curr_turn = detailed_turns[i]

            # Check if current turn references previous content
            prev_keywords = set(prev_turn.message.lower().split())
            curr_keywords = set(curr_turn.message.lower().split())

            overlap = len(prev_keywords.intersection(curr_keywords))
            if overlap == 0:
                flow_score *= 0.9  # Penalize lack of connection
                issues.append(f"Turn {i+1} doesn't connect to turn {i}")

            # Check for speaker talking to themselves
            if prev_turn.speaker == curr_turn.speaker:
                issues.append(f"Speaker '{curr_turn.speaker}' has consecutive turns")
                flow_score *= 0.8

        # 4. Check for repetition
        messages = [turn.message for turn in detailed_turns]
        unique_messages = set(messages)
        if len(unique_messages) < len(messages):
            issues.append("Duplicate messages detected")
            flow_score *= 0.7

        # 5. Calculate coherence score
        coherence_score = (
            flow_score * 0.4 +
            (1.0 - topic_drift) * 0.3 +
            (sum(speaker_consistency.values()) / max(len(speaker_consistency), 1)) * 0.3
        )

        # Determine if consistent overall
        is_consistent = (
            coherence_score > 0.5 and
            len(issues) < 3 and
            flow_score > 0.5
        )

        details = f"Speakers: {len(speakers)}, Turns: {len(detailed_turns)}, "
        details += f"Topic overlap: {topic_overlap:.2f}, Flow: {flow_score:.2f}"

        # Calculate overall score
        overall_score = (coherence_score * 0.3 +
                        (1.0 - topic_drift) * 0.3 +
                        flow_score * 0.4)

        return ConsistencyCheck(
            is_consistent=is_consistent,
            coherence_score=min(1.0, coherence_score),
            issues_found=issues,
            topic_drift=topic_drift,
            speaker_consistency=speaker_consistency,
            logical_flow_score=flow_score,
            details=details,
            overall_score=min(1.0, overall_score)
        )

    def _calculate_cost(self, tokens: int) -> float:
        """
        Calculate the cost based on tokens used.

        Args:
            tokens: Total tokens used

        Returns:
            Cost in USD
        """
        rate = self.cost_per_million.get(self.model, 0.18)
        return (tokens / 1_000_000) * rate

    async def generate(
        self,
        context: str,
        num_turns: int = 6,
        speakers: Optional[List[str]] = None,
        conversation_style: str = "casual"
    ) -> ConversationResult:
        """
        Generate a multi-turn conversation.

        Args:
            context: Topic or scenario for the conversation
            num_turns: Number of conversation turns
            speakers: Optional list of speaker names
            conversation_style: Style of conversation

        Returns:
            ConversationResult with dialogue and validation
        """
        # Prepare speakers
        if not speakers:
            speakers = ["Alice", "Bob"] if num_turns > 2 else ["User", "Assistant"]

        speakers_str = ", ".join(speakers)
        speakers_desc = f"{speakers_str} (alternating turns)"

        # Add style-specific instructions
        style_instruction = self.STYLE_PROMPTS.get(
            conversation_style,
            "Maintain natural conversation flow."
        )

        # Build prompt
        prompt = self.CONVERSATION_PROMPT.format(
            num_turns=num_turns,
            context=context,
            speakers=speakers_str,
            conversation_style=conversation_style,
            speaker_name="{speaker_name}"
        )
        prompt += f"\n\nAdditional guidance: {style_instruction}"

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            dialogue, detailed_turns, errors = self._parse_dialogue_response(
                response,
                expected_speakers=speakers
            )

            # Ensure we have the expected number of turns
            if len(dialogue) < num_turns:
                errors.append(f"Generated {len(dialogue)} turns instead of {num_turns}")

            # Check consistency
            consistency_check = self._check_consistency(
                dialogue,
                detailed_turns,
                context
            )

            # Extract participants
            participants = list(set(turn.speaker for turn in detailed_turns))

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return ConversationResult(
                dialogue=dialogue,
                detailed_turns=detailed_turns,
                consistency_check=consistency_check,
                topic=context,
                participants=participants,
                conversation_type=conversation_style,
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost,
                parsing_errors=errors
            )

        except Exception as e:
            logger.error(f"Conversation generation failed: {e}")
            return ConversationResult(
                dialogue=[],
                detailed_turns=[],
                consistency_check=ConsistencyCheck(
                    is_consistent=False,
                    coherence_score=0.0,
                    issues_found=[str(e)],
                    topic_drift=1.0,
                    speaker_consistency={},
                    logical_flow_score=0.0,
                    details=f"Generation failed: {e}",
                    overall_score=0.0
                ),
                topic=context,
                participants=speakers,
                conversation_type=conversation_style,
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0,
                parsing_errors=[str(e)]
            )

    async def continue_conversation(
        self,
        previous_dialogue: List[str],
        num_additional_turns: int = 4
    ) -> ConversationResult:
        """
        Continue an existing conversation.

        Args:
            previous_dialogue: List of previous dialogue turns
            num_additional_turns: Number of turns to add

        Returns:
            ConversationResult with extended conversation
        """
        # Format previous dialogue
        previous_text = "\n".join(previous_dialogue)

        # Build continuation prompt
        prompt = self.CONTINUATION_PROMPT.format(
            num_additional_turns=num_additional_turns,
            previous_dialogue=previous_text
        )

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            new_dialogue, new_turns, errors = self._parse_dialogue_response(response)

            # Combine with previous
            all_dialogue = previous_dialogue + new_dialogue

            # Renumber turns
            for i, turn in enumerate(new_turns):
                turn.turn_number = len(previous_dialogue) + i + 1

            # Extract context from previous dialogue
            context = "Continuation of previous conversation"

            # Check consistency of full conversation
            consistency_check = self._check_consistency(
                all_dialogue,
                new_turns,
                context
            )

            # Extract participants
            participants = list(set(
                turn.speaker for turn in new_turns
            ))

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return ConversationResult(
                dialogue=new_dialogue,  # Return only new dialogue
                detailed_turns=new_turns,
                consistency_check=consistency_check,
                topic=context,
                participants=participants,
                conversation_type="continuation",
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost,
                parsing_errors=errors
            )

        except Exception as e:
            logger.error(f"Conversation continuation failed: {e}")
            return ConversationResult(
                dialogue=[],
                detailed_turns=[],
                consistency_check=ConsistencyCheck(
                    is_consistent=False,
                    coherence_score=0.0,
                    issues_found=[str(e)],
                    topic_drift=1.0,
                    speaker_consistency={},
                    logical_flow_score=0.0,
                    details=f"Continuation failed: {e}",
                    overall_score=0.0
                ),
                topic="continuation",
                participants=[],
                conversation_type="continuation",
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0,
                parsing_errors=[str(e)]
            )

    async def generate_batch(
        self,
        contexts: List[Dict[str, Any]],
        max_concurrent: int = 3
    ) -> List[ConversationResult]:
        """
        Generate multiple conversations concurrently.

        Args:
            contexts: List of conversation specifications
            max_concurrent: Maximum concurrent API calls

        Returns:
            List of ConversationResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def generate_with_limit(spec: Dict[str, Any]) -> ConversationResult:
            async with semaphore:
                return await self.generate(
                    context=spec.get("context", ""),
                    num_turns=spec.get("num_turns", 6),
                    speakers=spec.get("speakers"),
                    conversation_style=spec.get("style", "casual")
                )

        tasks = [generate_with_limit(spec) for spec in contexts]
        return await asyncio.gather(*tasks)


# Example usage and testing
async def main():
    """Example usage of the baseline conversation generator."""
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("TOGETHER_API_KEY")

    if not api_key:
        print("Please set TOGETHER_API_KEY in your .env file")
        return

    # Initialize generator
    generator = BaselineConversationGenerator(api_key=api_key)

    print("=" * 60)
    print("Baseline Conversation Generation Results")
    print("=" * 60)

    # Test 1: Casual conversation
    print("\n1. Casual Conversation")
    print("-" * 40)

    result = await generator.generate(
        context="Planning a weekend hiking trip to the mountains",
        num_turns=6,
        speakers=["Alice", "Bob"],
        conversation_style="casual"
    )

    print(f"Topic: {result.topic}")
    print(f"Participants: {', '.join(result.participants)}")
    print(f"\nDialogue ({len(result.dialogue)} turns):")
    for turn in result.dialogue:
        print(f"  {turn}")

    print(f"\nConsistency Check:")
    print(f"  Coherence: {result.consistency_check.coherence_score:.2f}")
    print(f"  Topic Drift: {result.consistency_check.topic_drift:.2f}")
    print(f"  Logical Flow: {result.consistency_check.logical_flow_score:.2f}")
    print(f"  Issues: {result.consistency_check.issues_found[:2] if result.consistency_check.issues_found else 'None'}")
    print(f"\nCost: ${result.cost_usd:.6f}")

    # Test 2: Technical conversation
    print("\n2. Technical Conversation")
    print("-" * 40)

    tech_result = await generator.generate(
        context="Debugging a memory leak in a Python application",
        num_turns=4,
        speakers=["Developer", "Senior Engineer"],
        conversation_style="technical"
    )

    print(f"Generated {len(tech_result.dialogue)} turns")
    for turn in tech_result.dialogue[:3]:
        print(f"  {turn[:100]}...")
    print(f"Consistency: {'✓' if tech_result.consistency_check.is_consistent else '✗'}")

    # Test 3: Conversation continuation
    print("\n3. Conversation Continuation")
    print("-" * 40)

    continuation = await generator.continue_conversation(
        previous_dialogue=result.dialogue[:3],
        num_additional_turns=3
    )

    print(f"Added {len(continuation.dialogue)} turns:")
    for turn in continuation.dialogue:
        print(f"  {turn}")


if __name__ == "__main__":
    asyncio.run(main())