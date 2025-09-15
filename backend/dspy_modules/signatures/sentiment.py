"""
Sentiment Analysis Signature for DSPy framework.

This module defines the signature for sentiment analysis tasks,
including sentiment classification, confidence scoring, and reasoning.
"""

from typing import Literal
import dspy


class SentimentSignature(dspy.Signature):
    """
    Analyze sentiment with detailed reasoning.

    This signature performs sentiment analysis on input text,
    providing not just the classification but also confidence
    and step-by-step reasoning for the analysis.
    """

    # Input field
    text: str = dspy.InputField(
        desc="Text to analyze for sentiment. Can be a single sentence or multiple paragraphs."
    )

    # Output fields with detailed descriptions
    reasoning: str = dspy.OutputField(
        desc="Step-by-step analysis explaining the sentiment determination. "
             "Should identify key phrases, context, tone, and linguistic markers."
    )

    sentiment: Literal["positive", "negative", "neutral"] = dspy.OutputField(
        desc="Sentiment classification: 'positive', 'negative', or 'neutral'. "
             "Must be exactly one of these three values."
    )

    confidence: float = dspy.OutputField(
        desc="Confidence score between 0.0 and 1.0 indicating certainty of the sentiment classification. "
             "0.0 = completely uncertain, 1.0 = completely certain."
    )


class DetailedSentimentSignature(dspy.Signature):
    """
    Extended sentiment analysis with additional emotional dimensions.

    This signature provides more nuanced sentiment analysis including
    emotion detection and aspect-based sentiment.
    """

    # Input field
    text: str = dspy.InputField(
        desc="Text to analyze for sentiment and emotions"
    )

    # Core sentiment outputs
    reasoning: str = dspy.OutputField(
        desc="Detailed analysis of sentiment indicators and context"
    )

    sentiment: Literal["positive", "negative", "neutral", "mixed"] = dspy.OutputField(
        desc="Overall sentiment classification, including 'mixed' for texts with conflicting sentiments"
    )

    confidence: float = dspy.OutputField(
        desc="Confidence score from 0.0 to 1.0"
    )

    # Additional emotion analysis
    primary_emotion: str = dspy.OutputField(
        desc="Primary emotion detected (e.g., joy, anger, sadness, fear, surprise, disgust)"
    )

    sentiment_strength: Literal["very_weak", "weak", "moderate", "strong", "very_strong"] = dspy.OutputField(
        desc="Intensity of the detected sentiment"
    )