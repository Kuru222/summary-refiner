"""Reference-free scoring and refinement of summaries with a local language model."""
from .check import unsupported
from .facts import Word, split_words
from .llm import LLM
from .loop import refine
from .scorer import Score, score, score_chunked

__all__ = ["LLM", "Score", "Word", "refine", "score", "score_chunked", "split_words", "unsupported"]
