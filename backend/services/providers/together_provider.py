"""
Together.ai Provider for LLM API calls with cost tracking and metrics.
"""

import asyncio
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import logging
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
import httpx
from together import Together, AsyncTogether
from together.error import (
    RateLimitError,
    APIConnectionError,
    APIError,
)

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result from a generation request."""
    text: str
    usage: Dict[str, int]
    latency_ms: float
    cost_usd: float
    model: str
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "text": self.text,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "cost_usd": self.cost_usd,
            "model": self.model,
            "timestamp": self.timestamp,
        }


class TogetherProvider:
    """
    Provider wrapper for Together.ai API with cost tracking and metrics.
    """

    # Cost per million tokens 
    MODEL_COSTS = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
        "meta-llama/Llama-3.2-11B-Vision-Instruct": 0.18,
        "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
        "meta-llama/Llama-3.2-3B-Instruct-Turbo": 0.06,
        "Qwen/Qwen2.5-7B-Instruct-Turbo": 0.30,
        "Qwen/Qwen2.5-72B-Instruct-Turbo": 1.20,
    }

    # Default fallback cost if model not in list
    DEFAULT_COST_PER_MILLION = 0.18

    def __init__(
        self,
        api_key: str,
        max_retries: int = 3,
        timeout: float = 30.0,
        rate_limit_delay: float = 0.1,
    ):
        """
        Initialize Together.ai provider.

        Args:
            api_key: Together.ai API key
            max_retries: Maximum number of retry attempts
            timeout: Request timeout in seconds
            rate_limit_delay: Delay between requests to avoid rate limits
        """
        self.api_key = api_key
        self.max_retries = max_retries
        self.timeout = timeout
        self.rate_limit_delay = rate_limit_delay

        # Initialize sync and async clients
        self.client = Together(api_key=api_key)
        self.async_client = AsyncTogether(api_key=api_key)

        # Metrics tracking
        self.total_requests = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.total_latency_ms = 0.0

        logger.info("TogetherProvider initialized")

    def calculate_cost(self, usage: Dict[str, int], model: str) -> float:
        """
        Calculate cost based on token usage and model.

        Args:
            usage: Token usage dictionary with 'total_tokens' or 'prompt_tokens' + 'completion_tokens'
            model: Model name

        Returns:
            Cost in USD
        """
        total_tokens = usage.get("total_tokens", 0)
        if total_tokens == 0:
            # Fallback to sum of prompt and completion tokens
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = prompt_tokens + completion_tokens

        # Get cost per million tokens for the model
        cost_per_million = self.MODEL_COSTS.get(model, self.DEFAULT_COST_PER_MILLION)

       
        cost_usd = (total_tokens / 1_000_000) * cost_per_million

        return round(cost_usd, 6)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
        reraise=True,
    )
    async def generate_async(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """
        Generate text using Together.ai API (async).

        Args:
            prompt: User prompt
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            system_prompt: Optional system prompt
            **kwargs: Additional parameters to pass to the API

        Returns:
            GenerationResult with text, metrics, and cost
        """
        start_time = time.time()

        try:
            # Prepare messages
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            # Add rate limit delay
            await asyncio.sleep(self.rate_limit_delay)

            # Make API call
            response = await self.async_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                **kwargs,
            )

            # Extract response data
            text = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            cost_usd = self.calculate_cost(usage, model)

            # Update provider metrics
            self.total_requests += 1
            self.total_tokens += usage["total_tokens"]
            self.total_cost += cost_usd
            self.total_latency_ms += latency_ms

            result = GenerationResult(
                text=text,
                usage=usage,
                latency_ms=round(latency_ms, 2),
                cost_usd=cost_usd,
                model=model,
                timestamp=time.time(),
            )

            logger.debug(
                f"Generated {usage['total_tokens']} tokens in {latency_ms:.2f}ms "
                f"(cost: ${cost_usd:.6f})"
            )

            return result

        except RateLimitError as e:
            logger.warning(f"Rate limit hit, retrying: {e}")
            raise
        except APIConnectionError as e:
            logger.error(f"API connection error: {e}")
            raise
        except APIError as e:
            logger.error(f"API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error in generate_async: {e}")
            raise

    def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """
        Generate text using Together.ai API (sync wrapper).

        Args:
            prompt: User prompt
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            system_prompt: Optional system prompt
            **kwargs: Additional parameters to pass to the API

        Returns:
            GenerationResult with text, metrics, and cost
        """
        # Run async function in sync context
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                self.generate_async(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    system_prompt=system_prompt,
                    **kwargs,
                )
            )
            return result
        finally:
            loop.close()

    async def generate_batch_async(
        self,
        prompts: List[str],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
        max_concurrent: int = 5,
        **kwargs,
    ) -> List[GenerationResult]:
        """
        Generate text for multiple prompts concurrently (async).

        Args:
            prompts: List of prompts
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            system_prompt: Optional system prompt
            max_concurrent: Maximum concurrent requests
            **kwargs: Additional parameters to pass to the API

        Returns:
            List of GenerationResults
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def generate_with_semaphore(prompt: str) -> GenerationResult:
            async with semaphore:
                return await self.generate_async(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    system_prompt=system_prompt,
                    **kwargs,
                )

        # Create tasks for all prompts
        tasks = [generate_with_semaphore(prompt) for prompt in prompts]

        # Execute concurrently
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle any exceptions
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error generating for prompt {i}: {result}")
                # Create a failed result
                final_results.append(
                    GenerationResult(
                        text="[Generation failed]",
                        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        latency_ms=0.0,
                        cost_usd=0.0,
                        model=model,
                        timestamp=time.time(),
                    )
                )
            else:
                final_results.append(result)

        return final_results

    def generate_batch(
        self,
        prompts: List[str],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
        top_p: float = 0.9,
        system_prompt: Optional[str] = None,
        max_concurrent: int = 5,
        **kwargs,
    ) -> List[GenerationResult]:
        """
        Generate text for multiple prompts (sync wrapper).

        Args:
            prompts: List of prompts
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            system_prompt: Optional system prompt
            max_concurrent: Maximum concurrent requests
            **kwargs: Additional parameters to pass to the API

        Returns:
            List of GenerationResults
        """
        # Run async function in sync context
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            results = loop.run_until_complete(
                self.generate_batch_async(
                    prompts=prompts,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    system_prompt=system_prompt,
                    max_concurrent=max_concurrent,
                    **kwargs,
                )
            )
            return results
        finally:
            loop.close()

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get provider metrics.

        Returns:
            Dictionary with metrics
        """
        avg_latency = (
            self.total_latency_ms / self.total_requests
            if self.total_requests > 0
            else 0
        )

        return {
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost, 4),
            "average_latency_ms": round(avg_latency, 2),
            "average_tokens_per_request": (
                self.total_tokens // self.total_requests
                if self.total_requests > 0
                else 0
            ),
        }

    def reset_metrics(self):
        """Reset all metrics."""
        self.total_requests = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.total_latency_ms = 0.0
        logger.info("Provider metrics reset")


# Example usage and testing
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    # Load environment variables
    load_dotenv()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialize provider
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        raise ValueError("TOGETHER_API_KEY not found in environment")

    provider = TogetherProvider(api_key=api_key)

    # Test single generation
    print("\n=== Testing single generation ===")
    result = provider.generate(
        prompt="What is the capital of France? Answer in one word.",
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature=0.1,
        max_tokens=10,
    )

    print(f"Response: {result.text}")
    print(f"Tokens: {result.usage}")
    print(f"Latency: {result.latency_ms}ms")
    print(f"Cost: ${result.cost_usd:.6f}")

    # Test batch generation
    print("\n=== Testing batch generation ===")
    prompts = [
        "What is 2+2?",
        "Name a color of the sky.",
        "What is the largest planet?",
    ]

    results = provider.generate_batch(
        prompts=prompts,
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        temperature=0.1,
        max_tokens=20,
        max_concurrent=3,
    )

    for i, result in enumerate(results):
        print(f"\nPrompt {i+1}: {prompts[i]}")
        print(f"Response: {result.text}")
        print(f"Cost: ${result.cost_usd:.6f}")

    # Show metrics
    print("\n=== Provider Metrics ===")
    metrics = provider.get_metrics()
    for key, value in metrics.items():
        print(f"{key}: {value}")