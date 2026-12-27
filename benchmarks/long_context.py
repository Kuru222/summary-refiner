"""Is an article still used when it is buried in a very long document?

A human summary and a copy with one planted error are scored against a document
made of unrelated articles with the right one at a given depth. Chance is 50%.

    python -m benchmarks.long_context
"""
import random

import numpy as np

from refiner import LLM, score, score_chunked

from .common import corrupt, save, summeval

LENGTHS, DEPTHS, CASES = (4_000, 30_000), (0.0, 0.5, 1.0), 20


def bury(llm, docs, i, tokens, depth, rng):
    """Fill up to `tokens` with the other articles (repeated if they run out)."""
    lengths = [len(llm.tok(d["text"])["input_ids"]) for d in docs] if not hasattr(bury, "n") else bury.n
    bury.n = lengths
    others, total = [], lengths[i]
    while True:
        order = [j for j in range(len(docs)) if j != i]
        rng.shuffle(order)
        for j in order:
            if total + lengths[j] + 2 > tokens:
                cut = round(depth * len(others))
                return "\n\n".join(others[:cut] + [docs[i]["text"]] + others[cut:])
            others.append(docs[j]["text"])
            total += lengths[j] + 2


def main():
    llm, docs, cases = LLM(), summeval(), []
    for i, d in enumerate(docs):
        c = corrupt(d["human_summaries"][0], d["text"], random.Random(i))
        if c and len(cases) < CASES:
            cases.append((i, d["human_summaries"][0], c[0]))

    def run(fn, tokens, depth, cases=cases):
        wins, ground = [], []
        for i, clean, bad in cases:
            text = bury(llm, docs, i, tokens, depth, random.Random(i))
            a, b = fn(llm, text, [clean, bad])
            wins.append(b.weighted_perplexity > a.weighted_perplexity)
            ground.append(a.grounding)
        return {"true_summary_preferred": float(np.mean(wins)), "grounding": float(np.mean(ground))}

    alone = [score(llm, docs[i]["text"], [c, b]) for i, c, b in cases]
    out = {"cases": len(cases), "article_alone": {
        "true_summary_preferred": float(np.mean([b.weighted_perplexity > a.weighted_perplexity for a, b in alone])),
        "grounding": float(np.mean([a.grounding for a, _ in alone]))}}
    for tokens in LENGTHS:
        out[f"whole_{tokens}"] = {str(d): run(score, tokens, d) for d in DEPTHS}
        print(tokens, out[f"whole_{tokens}"], flush=True)
    out["chunked_30000"] = {"0.5": run(score_chunked, 30_000, 0.5)}
    print(out["chunked_30000"], flush=True)
    out["chunked_100000"] = {"0.5": run(score_chunked, 100_000, 0.5, cases[:10]), "cases": 10}
    save("long_context", out)


if __name__ == "__main__":
    main()
