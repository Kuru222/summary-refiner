"""Plant one wrong name or number in a human summary: is it found, and fixed?

    python -m benchmarks.repair detect    also chooses the flagging threshold
    python -m benchmarks.repair fix
Documents 0-49 choose the threshold; 50-99 are used for every reported number.
"""
import random
import re
import sys

import numpy as np

from refiner import LLM, refine, score
from refiner.loop import THRESHOLDS, room

from .common import SUFFIX, corrupt, save, summeval


def cases(docs, per_article=4):
    out = []
    for i, d in enumerate(docs):
        for j, clean in enumerate(d["human_summaries"][:per_article]):
            c = corrupt(clean, d["text"], random.Random(1000 * i + j))
            if c:
                out.append((i, d["text"], clean, *c))
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg).mean() + (pos[:, None] >= neg).mean()) / 2)


def detect(llm, docs):
    rows = {"dev": [], "test": []}
    pairs = []
    for i, src, clean, bad, w, planted in cases(docs):
        a, b = score(llm, src, [clean, bad])
        if i >= 50:
            pairs.append([b.perplexity > a.perplexity, b.weighted_perplexity > a.weighted_perplexity,
                          b.grounding < a.grounding])
        hit = next(x for x in b.words if x.word.start == w.start)
        rows["dev" if i < 50 else "test"].append(
            (hit, [x for x in a.words if x.word.kind == "fact"]))

    def rates(part, t, key):
        found = np.mean([key(h) < t for h, _ in rows[part]])
        false = np.mean([key(x) < t for _, fs in rows[part] for x in fs])
        return found, false

    grid = np.arange(-15, -1, 0.25)
    best = max(grid, key=lambda t: np.subtract(*rates("dev", t, lambda x: x.cond)))
    found, false = rates("test", best, lambda x: x.cond)
    clean = [x for _, fs in rows["test"] for x in fs]
    save("detection" + SUFFIX, {
        "test_cases": len(rows["test"]), "threshold_from_dev": float(best),
        "planted_errors_flagged": float(found), "original_facts_flagged": float(false),
        "auc_cond": auc([-h.cond for h, _ in rows["test"]], [-x.cond for x in clean]),
        "auc_cond_minus_prior": auc([h.prior - h.cond for h, _ in rows["test"]], [x.prior - x.cond for x in clean]),
        "corrupted_scored_worse_than_original": dict(zip(
            ("perplexity", "weighted_perplexity", "grounding"), np.mean(pairs, 0).tolist()))})


UNGUIDED = ("Article:\n{}\n\nSummary:\n{}\n\nThe summary may contain a factual mistake. Check it against the article, "
            "correct anything that is wrong and keep everything else unchanged. Reply with the corrected summary only.")


def has(word, text):
    return re.search(rf"\b{re.escape(word.lower())}\b", text.lower()) is not None


def fix(llm, docs):
    """'Fixed' means the planted word is gone and the right one is back."""
    def last(steps):
        return [x for x in steps if x.accepted][-1].summary

    methods = {"refinement loop": lambda s, b: last(refine(llm, s, b)),
               "loop without swaps": lambda s, b: last(refine(llm, s, b, swap=False)),
               "unguided prompt": lambda s, b: llm.generate(UNGUIDED.format(s, b), room(llm, b))}
    n, rows, examples = 0, {m: [] for m in methods}, []
    grew = {m: [] for m in methods}
    for i, src, clean, bad, w, planted in cases(docs, per_article=2):
        if i < 50 or has(w.text, bad):  # skip if the right word also appears elsewhere
            continue
        n += 1
        for m, run in methods.items():
            text = run(src, bad)
            kept = {x.lower() for x in re.findall(r"\w+", clean)}
            now = {x.lower() for x in re.findall(r"\w+", text)}
            rows[m].append((has(w.text, text) and not has(planted, text), not has(planted, text),
                            len(kept & now) / len(kept)))
            grew[m].append(len(text.split()) > 1.5 * len(bad.split()))
            if m == "refinement loop" and len(examples) < 6:
                examples.append({"right": w.text, "planted": planted, "before": bad, "after": text})
    save("repair" + SUFFIX, {"cases": n, "threshold": THRESHOLDS[llm.name],
                    "methods": {m: dict(zip(("fixed", "error_removed", "original_words_kept"),
                                            np.mean(r, 0).tolist()))
                                | {"grew_over_50_percent": float(np.mean(grew[m]))} for m, r in rows.items()},
                    "first_examples": examples})


if __name__ == "__main__":
    {"detect": detect, "fix": fix}[sys.argv[1]](LLM(), summeval())
