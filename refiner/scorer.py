"""Reference-free summary scores from token log-likelihoods.

For summary S and source T, with token log-probabilities given the source
(cond) and without it (prior):

    perplexity           exp(-mean cond)
    weighted_perplexity  the same with facts weighted 3, content 1, stop-words 0.2
    grounding            weighted mean of (cond - prior): how much the source
                         raises the likelihood. Generic wording is likely either
                         way, so this counters likelihood bias.
"""
import math
from dataclasses import dataclass

from .facts import WEIGHTS, split_words

SUMMARISE = "Summarize the following article in a few sentences.\n\nArticle:\n{}"
NO_SOURCE = "Write a short summary of a news article in a few sentences."


@dataclass
class WordScore:
    word: object
    cond: float   # log P(word | source, earlier words)
    prior: float  # log P(word | earlier words)


@dataclass
class Score:
    perplexity: float
    weighted_perplexity: float
    grounding: float
    words: list

    def flagged(self, threshold):
        """Facts the model finds unlikely given the source."""
        return [w for w in self.words if w.word.kind == "fact" and w.cond < threshold]


def combine(summary, source, cond, prior, offsets):
    words = split_words(summary, source)
    owners = [next((i for i, w in enumerate(words) if s < w.end and e > w.start), None) for s, e in offsets]
    weights = [WEIGHTS[words[i].kind] if i is not None else WEIGHTS["stop"] for i in owners]
    total = sum(weights)
    scored = [WordScore(w, sum(c for c, o in zip(cond, owners) if o == i),
                        sum(p for p, o in zip(prior, owners) if o == i)) for i, w in enumerate(words)]
    return Score(math.exp(-sum(cond) / len(cond)),
                 math.exp(-sum(w * c for w, c in zip(weights, cond)) / total),
                 sum(w * (c - p) for w, c, p in zip(weights, cond, prior)) / total,
                 scored)


def score(llm, source, summaries):
    """Score one summary (str) or several (list) of the same source."""
    many = [summaries] if isinstance(summaries, str) else list(summaries)
    cond = llm.logprobs(SUMMARISE.format(source), many)
    prior = llm.logprobs(NO_SOURCE, many)
    out = [combine(s, source, c, p, off) for s, (c, off), (p, _) in zip(many, cond, prior)]
    return out[0] if isinstance(summaries, str) else out


def chunks(llm, source, size, overlap):
    ids = llm.tok(source, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    start = 0
    while True:
        part = ids[start:start + size]
        yield source[part[0][0]:part[-1][1]]
        if start + size >= len(ids):
            return
        start += size - overlap


def score_chunked(llm, source, summaries, size=2000, overlap=400):
    """For long documents: score against each chunk and keep, for every token,
    the chunk that supports it best. No chunk has a 'middle' to get lost in."""
    many = [summaries] if isinstance(summaries, str) else list(summaries)
    best = None
    for part in chunks(llm, source, size, overlap):
        rows = llm.logprobs(SUMMARISE.format(part), many)
        best = rows if best is None else [
            ([max(a, b) for a, b in zip(x, y)], off) for (x, off), (y, _) in zip(best, rows)]
    prior = llm.logprobs(NO_SOURCE, many)
    out = [combine(s, source, c, p, off) for s, (c, off), (p, _) in zip(many, best, prior)]
    return out[0] if isinstance(summaries, str) else out
