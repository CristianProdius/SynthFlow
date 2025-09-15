"""
Baseline reasoning implementation using direct Together.ai API calls.

This module implements step-by-step reasoning using manual prompt engineering
without DSPy framework, for comparison purposes.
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

logger = logging.getLogger(__name__)


@dataclass
class ReasoningStep:
    """Single step in the reasoning process."""
    step_number: int
    description: str
    reasoning: str
    result: Optional[str] = None
    confidence: float = 0.8


@dataclass
class ReasoningResult:
    """Result of reasoning process."""
    reasoning_steps: List[str]  # Simple list of step descriptions
    detailed_steps: List[ReasoningStep]  # Detailed step objects
    solution: str
    confidence: float  # 0.0 to 1.0
    approach: str  # Type of reasoning used
    assumptions: List[str]
    raw_response: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    parsing_errors: List[str] = field(default_factory=list)


class BaselineReasoningEngine:
    """
    Baseline reasoning engine using manual prompt engineering.

    This implementation uses carefully crafted prompts to guide step-by-step
    reasoning without DSPy's automatic optimization.
    """

    # Primary prompt template - Chain of Thought style
    PROMPT_TEMPLATE_COT = """You are an expert problem solver who excels at breaking down complex problems into clear, logical steps.

Problem: {problem}

{problem_context}

Instructions:
1. Analyze the problem carefully
2. Break down the solution into clear, numbered steps
3. Show your reasoning for each step
4. Arrive at a final solution
5. Rate your confidence in the solution (0.0 to 1.0)

Format your response EXACTLY as follows:

APPROACH: [Type of reasoning: deductive/inductive/analytical/mathematical]

ASSUMPTIONS:
- [List any assumptions made]

REASONING STEPS:
Step 1: [Brief description]
Reasoning: [Detailed explanation of why this step is necessary and what it accomplishes]
Result: [Intermediate result or conclusion from this step]

Step 2: [Brief description]
Reasoning: [Detailed explanation]
Result: [Intermediate result]

[Continue for all steps...]

SOLUTION: [Final answer or solution to the problem]

CONFIDENCE: [0.0 to 1.0]

VERIFICATION: [Brief check that the solution is correct]"""

    # JSON-formatted prompt for structured output
    PROMPT_TEMPLATE_JSON = """Solve this problem step-by-step: {problem}

{problem_context}

Return your solution as a JSON object with this structure:
{{
  "approach": "deductive|inductive|analytical|mathematical",
  "assumptions": ["assumption 1", "assumption 2"],
  "reasoning_steps": [
    {{
      "step_number": 1,
      "description": "What this step does",
      "reasoning": "Why this step is necessary",
      "result": "Intermediate result"
    }}
  ],
  "solution": "Final answer",
  "confidence": 0.0-1.0,
  "verification": "How we know the solution is correct"
}}"""

    # Mathematical reasoning template
    PROMPT_TEMPLATE_MATH = """Solve this mathematical problem step-by-step: {problem}

Show all calculations and mathematical reasoning.

Format:
GIVEN: [What information is provided]
FIND: [What we need to solve for]
APPROACH: [Mathematical method to use]

SOLUTION:
Step 1: [Description]
Calculation: [Show the math]
Result: [Intermediate answer]

[Continue steps...]

FINAL ANSWER: [Solution with units if applicable]
CONFIDENCE: [0.0 to 1.0]
CHECK: [Verify by substitution or alternative method]"""

    # Logical reasoning template
    PROMPT_TEMPLATE_LOGICAL = """Solve this logical problem: {problem}

Use formal logical reasoning.

Format:
PREMISES:
P1: [First premise]
P2: [Second premise]
[etc.]

LOGICAL STEPS:
1. [Logical operation or inference]
   Justification: [Why this step is valid]
   Conclusion: [What we can deduce]

[Continue...]

CONCLUSION: [Final logical conclusion]
CONFIDENCE: [0.0 to 1.0]
VALIDITY: [Check for logical fallacies or issues]"""

    def __init__(
        self,
        api_key: str,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature: float = 0.3,  # Lower for more logical consistency
        max_tokens: int = 1500,
        api_base: str = "https://api.together.xyz/v1",
        use_json_format: bool = False
    ):
        """
        Initialize the baseline reasoning engine.

        Args:
            api_key: Together.ai API key
            model: Model to use for reasoning
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            api_base: Together.ai API base URL
            use_json_format: Whether to use JSON-formatted output
        """
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base
        self.use_json_format = use_json_format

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

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """
        Parse JSON-formatted response.

        Args:
            response: Raw LLM response

        Returns:
            Parsed data dictionary
        """
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                return json.loads(json_str)
        except (json.JSONDecodeError, AttributeError) as e:
            logger.warning(f"JSON parsing failed: {e}")

        return {}

    def _parse_text_response(self, response: str) -> Dict[str, Any]:
        """
        Parse text-formatted response.

        Args:
            response: Raw LLM response

        Returns:
            Parsed data dictionary
        """
        data = {
            "approach": "analytical",
            "assumptions": [],
            "reasoning_steps": [],
            "solution": "",
            "confidence": 0.7,
            "verification": ""
        }

        # Extract approach
        approach_match = re.search(r'APPROACH:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if approach_match:
            data["approach"] = approach_match.group(1).strip().lower()

        # Extract assumptions
        assumptions_match = re.search(
            r'ASSUMPTIONS?:\s*\n((?:[-•]\s*.+?\n)+)',
            response,
            re.IGNORECASE | re.MULTILINE
        )
        if assumptions_match:
            assumptions_text = assumptions_match.group(1)
            data["assumptions"] = [
                line.strip().lstrip('-•').strip()
                for line in assumptions_text.split('\n')
                if line.strip()
            ]

        # Extract reasoning steps
        steps_pattern = re.compile(
            r'Step\s+(\d+):\s*(.+?)\n'
            r'(?:Reasoning|Explanation):\s*(.+?)\n'
            r'(?:Result|Conclusion|Answer)?:?\s*(.+?)(?=Step\s+\d+:|SOLUTION:|FINAL|$)',
            re.IGNORECASE | re.DOTALL
        )

        for match in steps_pattern.finditer(response):
            step_num, desc, reasoning, result = match.groups()
            data["reasoning_steps"].append({
                "step_number": int(step_num),
                "description": desc.strip(),
                "reasoning": reasoning.strip(),
                "result": result.strip() if result else None
            })

        # If no structured steps found, try simpler pattern
        if not data["reasoning_steps"]:
            simple_steps = re.findall(
                r'(?:Step\s*\d+[:\.]?|[\d]+[:\.])\s*(.+?)(?=Step\s*\d+|[\d]+[:\.]|SOLUTION|$)',
                response,
                re.IGNORECASE | re.DOTALL
            )
            for i, step in enumerate(simple_steps, 1):
                data["reasoning_steps"].append({
                    "step_number": i,
                    "description": step.strip()[:100],  # Limit length
                    "reasoning": step.strip(),
                    "result": None
                })

        # Extract solution
        solution_match = re.search(
            r'(?:SOLUTION|FINAL ANSWER|CONCLUSION|ANSWER):\s*(.+?)(?:CONFIDENCE|VERIFICATION|$)',
            response,
            re.IGNORECASE | re.DOTALL
        )
        if solution_match:
            data["solution"] = solution_match.group(1).strip()

        # Extract confidence
        confidence_match = re.search(r'CONFIDENCE:\s*([\d.]+)', response, re.IGNORECASE)
        if confidence_match:
            try:
                conf = float(confidence_match.group(1))
                data["confidence"] = max(0.0, min(1.0, conf))
            except ValueError:
                pass

        # Extract verification
        verification_match = re.search(
            r'(?:VERIFICATION|CHECK|VALIDATE):\s*(.+?)(?:$|\n\n)',
            response,
            re.IGNORECASE | re.DOTALL
        )
        if verification_match:
            data["verification"] = verification_match.group(1).strip()

        return data

    def _select_prompt_template(
        self,
        problem: str,
        problem_type: Optional[str] = None
    ) -> str:
        """
        Select appropriate prompt template based on problem type.

        Args:
            problem: The problem statement
            problem_type: Optional problem type hint

        Returns:
            Selected prompt template
        """
        if problem_type:
            problem_type = problem_type.lower()
            if "math" in problem_type or "calc" in problem_type:
                return self.PROMPT_TEMPLATE_MATH
            elif "logic" in problem_type or "deduc" in problem_type:
                return self.PROMPT_TEMPLATE_LOGICAL

        # Detect problem type from content
        math_indicators = ["calculate", "solve for", "equation", "=", "+", "-", "*", "/", "^"]
        logic_indicators = ["if", "then", "therefore", "implies", "conclude", "premise"]

        problem_lower = problem.lower()
        if any(indicator in problem_lower for indicator in math_indicators):
            return self.PROMPT_TEMPLATE_MATH
        elif any(indicator in problem_lower for indicator in logic_indicators):
            return self.PROMPT_TEMPLATE_LOGICAL

        # Default to JSON or COT template
        return self.PROMPT_TEMPLATE_JSON if self.use_json_format else self.PROMPT_TEMPLATE_COT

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

    async def reason(
        self,
        problem: str,
        problem_type: Optional[str] = None,
        constraints: Optional[str] = None
    ) -> ReasoningResult:
        """
        Solve a problem using step-by-step reasoning.

        Args:
            problem: Problem statement to solve
            problem_type: Optional type hint (mathematical, logical, analytical)
            constraints: Optional constraints or requirements

        Returns:
            ReasoningResult with steps and solution
        """
        # Build context
        problem_context = ""
        if problem_type:
            problem_context += f"Problem Type: {problem_type}\n"
        if constraints:
            problem_context += f"Constraints: {constraints}\n"

        # Select and format prompt
        template = self._select_prompt_template(problem, problem_type)
        prompt = template.format(
            problem=problem,
            problem_context=problem_context
        )

        try:
            # Call API
            response, stats = await self._call_together_api(prompt)

            # Parse response
            if self.use_json_format or "json" in template.lower():
                data = self._parse_json_response(response)
            else:
                data = self._parse_text_response(response)

            # Extract and format data
            reasoning_steps = []
            detailed_steps = []

            for i, step in enumerate(data.get("reasoning_steps", []), 1):
                if isinstance(step, dict):
                    # Create simple step description
                    step_desc = step.get("description", f"Step {i}")
                    reasoning_steps.append(step_desc)

                    # Create detailed step
                    detailed_steps.append(ReasoningStep(
                        step_number=step.get("step_number", i),
                        description=step_desc,
                        reasoning=step.get("reasoning", ""),
                        result=step.get("result"),
                        confidence=0.8  # Default confidence per step
                    ))
                else:
                    # Handle simple string steps
                    reasoning_steps.append(str(step))
                    detailed_steps.append(ReasoningStep(
                        step_number=i,
                        description=str(step),
                        reasoning=str(step),
                        result=None,
                        confidence=0.8
                    ))

            # Ensure we have at least one step
            if not reasoning_steps:
                reasoning_steps = ["Analyzed the problem and computed the solution"]
                detailed_steps = [ReasoningStep(
                    step_number=1,
                    description="Direct solution",
                    reasoning="The problem has a straightforward solution",
                    result=data.get("solution", ""),
                    confidence=0.7
                )]

            # Calculate cost
            cost = self._calculate_cost(stats["tokens_used"])

            return ReasoningResult(
                reasoning_steps=reasoning_steps,
                detailed_steps=detailed_steps,
                solution=data.get("solution", "Unable to determine solution"),
                confidence=data.get("confidence", 0.7),
                approach=data.get("approach", "analytical"),
                assumptions=data.get("assumptions", []),
                raw_response=response,
                latency_ms=stats["latency_ms"],
                tokens_used=stats["tokens_used"],
                cost_usd=cost,
                parsing_errors=[]
            )

        except Exception as e:
            logger.error(f"Reasoning failed: {e}")
            return ReasoningResult(
                reasoning_steps=["Error: Unable to complete reasoning"],
                detailed_steps=[],
                solution=f"Error: {str(e)}",
                confidence=0.0,
                approach="failed",
                assumptions=[],
                raw_response="",
                latency_ms=0.0,
                tokens_used=0,
                cost_usd=0.0,
                parsing_errors=[str(e)]
            )

    async def reason_batch(
        self,
        problems: List[Dict[str, Any]],
        max_concurrent: int = 3
    ) -> List[ReasoningResult]:
        """
        Solve multiple problems concurrently.

        Args:
            problems: List of problem dictionaries with 'problem', 'type', 'constraints'
            max_concurrent: Maximum concurrent API calls

        Returns:
            List of ReasoningResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def reason_with_limit(problem_dict: Dict[str, Any]) -> ReasoningResult:
            async with semaphore:
                return await self.reason(
                    problem=problem_dict.get("problem", ""),
                    problem_type=problem_dict.get("type"),
                    constraints=problem_dict.get("constraints")
                )

        tasks = [reason_with_limit(p) for p in problems]
        return await asyncio.gather(*tasks)


# Example usage and testing
async def main():
    """Example usage of the baseline reasoning engine."""
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("TOGETHER_API_KEY")

    if not api_key:
        print("Please set TOGETHER_API_KEY in your .env file")
        return

    # Initialize engine
    engine = BaselineReasoningEngine(api_key=api_key)

    # Test problems
    test_problems = [
        {
            "problem": "If a train travels 120 miles in 2 hours, what is its average speed?",
            "type": "mathematical"
        },
        {
            "problem": "All mammals are warm-blooded. Whales are mammals. What can we conclude about whales?",
            "type": "logical"
        },
        {
            "problem": "How would you design a system to track inventory in a warehouse with 10,000 items?",
            "type": "analytical"
        }
    ]

    print("=" * 60)
    print("Baseline Reasoning Results")
    print("=" * 60)

    for test in test_problems:
        result = await engine.reason(
            problem=test["problem"],
            problem_type=test.get("type")
        )

        print(f"\nProblem: {test['problem']}")
        print(f"Approach: {result.approach}")
        print(f"\nReasoning Steps:")
        for i, step in enumerate(result.reasoning_steps, 1):
            print(f"  {i}. {step}")

        print(f"\nSolution: {result.solution}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Latency: {result.latency_ms:.2f}ms")
        print(f"Cost: ${result.cost_usd:.6f}")
        print("-" * 40)


if __name__ == "__main__":
    asyncio.run(main())