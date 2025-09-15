"""
Rate limiter for API calls to prevent hitting rate limits.
"""

import asyncio
import time
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class RateLimiter:
    """Rate limiter using token bucket algorithm."""

    def __init__(
        self,
        max_requests_per_second: float = 5,
        burst_size: Optional[int] = None
    ):
        """
        Initialize rate limiter.

        Args:
            max_requests_per_second: Maximum sustained request rate
            burst_size: Maximum burst size (defaults to max_requests_per_second)
        """
        self.max_requests_per_second = max_requests_per_second
        self.burst_size = burst_size or int(max_requests_per_second)
        self.tokens = float(self.burst_size)
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()

    async def __aenter__(self):
        """Async context manager entry."""
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        pass

    async def acquire(self):
        """Acquire permission to make a request."""
        async with self.lock:
            while self.tokens < 1:
                # Calculate tokens to add
                now = time.monotonic()
                elapsed = now - self.last_update
                tokens_to_add = elapsed * self.max_requests_per_second

                # Add tokens up to burst size
                self.tokens = min(self.burst_size, self.tokens + tokens_to_add)
                self.last_update = now

                if self.tokens < 1:
                    # Wait until we have at least one token
                    wait_time = (1 - self.tokens) / self.max_requests_per_second
                    logger.debug(f"Rate limit reached, waiting {wait_time:.2f}s")
                    await asyncio.sleep(wait_time)

            # Consume one token
            self.tokens -= 1

    def reset(self):
        """Reset the rate limiter."""
        self.tokens = float(self.burst_size)
        self.last_update = time.monotonic()