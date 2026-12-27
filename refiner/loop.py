"""Draft, score, flag, revise; keep a revision only if it is a
small edit that scores better."""
import re
from dataclasses import dataclass

from .facts import split_words
from .scorer import SUMMARISE, score

# Log-probability below which a fact is flagged. Chosen for each model by
# benchmarks/repair.py on planted errors in SummEval articles 0-49.
THRESHOLDS = {"qwen": -9.75, "smollm2": -9.75}

REVISE = """Article:
{source}

Summary:
{summary}

These details in the summary may not match the article: {flags}.
Check each one against the article. Correct the ones that are wrong and keep everything else unchanged. \
Reply with the corrected summary only."""


def room(llm, summary):
    """Token limit for a rewrite: enough that long summaries are not cut off."""
    return max(220, 2 * len(llm.tok(summary)["input_ids"]))


def is_small_edit(old, new, keep=0.7, grow=1.3):
    """True if `new` keeps most words of `old` and is not much longer. Without
    this, copying the article verbatim would win: copied text is very likely."""
    a, b = re.findall(r"\w+", old.lower()), re.findall(r"\w+", new.lower())
    return len(set(a) & set(b)) >= keep * len(set(a)) and len(b) <= grow * len(a) + 3


@dataclass
class Step:
    summary: str
    score: object
    flags: list
    accepted: bool


def swap_fact(llm, source, summary, word, batch=16):
    """Replace one flagged word with the name or number from the article that
    makes the summary most likely. Returns (summary, score) or None."""
    number = word.text[0].isdigit()
    options = sorted({w.text for w in split_words(source, source) if w.kind == "fact"
                      and w.text[0].isdigit() == number and w.text.lower() != word.text.lower()})
    texts = [summary[:word.start] + o + summary[word.end:] for o in options]
    scored = [(t, s) for i in range(0, len(texts), batch)
              for t, s in zip(texts[i:i + batch], score(llm, source, texts[i:i + batch]))]
    return min(scored, key=lambda x: x[1].weighted_perplexity, default=None)


def refine(llm, source, summary=None, threshold=None, max_rounds=3, swap=True):
    """Return every step tried. The last accepted step is the result.

    Each round asks the model for a correction. If that is rejected and `swap`
    is on, the most suspicious fact is replaced using the scorer alone.
    """
    if threshold is None:
        threshold = THRESHOLDS[llm.name]
    summary = summary or llm.generate(SUMMARISE.format(source))

    def step(text, scored, accepted=True):
        return Step(text, scored, [w.word.text for w in scored.flagged(threshold)], accepted)

    best = step(summary, score(llm, source, summary))
    steps = [best]
    for _ in range(max_rounds):
        if not best.flags:
            break
        limit, accepted = best.score.weighted_perplexity, False
        flags = ", ".join(f'"{f}"' for f in dict.fromkeys(best.flags))
        text = llm.generate(REVISE.format(source=source, summary=best.summary, flags=flags), room(llm, best.summary))
        if text and text != best.summary:
            new = score(llm, source, text)
            accepted = is_small_edit(best.summary, text) and new.weighted_perplexity < limit
            steps.append(step(text, new, accepted))
        if not accepted and swap:
            worst = min(best.score.flagged(threshold), key=lambda w: w.cond).word
            found = swap_fact(llm, source, best.summary, worst)
            if found and found[1].weighted_perplexity < limit:
                accepted = True
                steps.append(step(*found))
        if not accepted:
            break  # generation is deterministic: retrying would give the same text
        best = steps[-1]
    return steps
