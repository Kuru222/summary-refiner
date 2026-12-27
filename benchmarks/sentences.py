"""Can a different question catch the real hallucinations that likelihood misses?

    python -m benchmarks.sentences judge | report

For every RAGTruth summary sentence, the model is asked whether the article
supports it, and P(Yes) is compared with the likelihood scores. A logistic
regression then combines the signals.

Fixed before any result was seen: one prompt, no variants tried; the combination
and all thresholds are fitted on the 100 development articles only. The test
articles are the ones used in benchmarks/real.py, so they are not new to the
project, but nothing here was chosen by looking at them.
"""
import json
import re
import sys

import numpy as np
from scipy.optimize import minimize

from refiner.check import sentences, supported

from .common import MODEL, SUFFIX, save
from .real import CACHE, auc, load, with_ci

FEATURES = ("judge", "perplexity", "least_likely_fact", "facts_missing", "words_missing")


def judge():
    from refiner import LLM
    llm, out = LLM(), {}
    for part, articles in load().items():
        out[part] = []
        for a in articles:
            spans = [sentences(r["response"]) for r in a["summaries"]]
            claims = [r["response"][s:e] for r, ss in zip(a["summaries"], spans) for s, e in ss]
            p = iter(supported(llm, a["text"], claims))
            out[part].append([[(s, e, next(p)) for s, e in ss] for ss in spans])
        print(part, len(articles), flush=True)
    (CACHE / f"judge{SUFFIX}.json").write_text(json.dumps(out))


def table(articles, scores, judged):
    """Per article, one row per sentence: hallucinated, then FEATURES (higher = more suspicious)."""
    out = []
    for a, ss, js in zip(articles, scores, judged):
        vocab, rows = set(re.findall(r"\w+", a["text"].lower())), []
        for r, s, j in zip(a["summaries"], ss, js):
            for start, end, p in j:
                words = [w for w in s["words"] if w[0] >= start and w[1] <= end]
                gone = [not set(re.findall(r"\w+", r["response"][w[0]:w[1]].lower())) <= vocab for w in words]
                facts = [w[3] for w in words if w[2] == "fact"]
                content = [g for g, w in zip(gone, words) if w[2] != "stop"]
                p = min(max(p, 1e-6), 1 - 1e-6)
                rows.append((any(start < l["end"] and end > l["start"] for l in r["labels"]),
                             np.log((1 - p) / p), -np.mean([w[3] for w in words]) if words else 0,
                             -min(facts, default=0), sum(g for g, w in zip(gone, words) if w[2] == "fact"),
                             np.mean(content) if content else 0))
        out.append(np.array(rows, float).reshape(-1, 6))
    return out


def fit(x, y, ridge=1.0):
    mean, sd = x.mean(0), x.std(0) + 1e-9
    z = np.c_[np.ones(len(x)), (x - mean) / sd]

    def loss(w):
        m = z @ w
        return np.sum(np.logaddexp(0, m) - y * m) + ridge * np.sum(w[1:] ** 2) / 2
    w = minimize(loss, np.zeros(z.shape[1]), method="BFGS").x
    return lambda q: np.c_[np.ones(len(q)), (q - mean) / sd] @ w, dict(zip(FEATURES, w[1:].round(3).tolist()))


def report():
    from refiner.loop import THRESHOLDS
    data = load()
    scores, judged = (json.loads((CACHE / f"{n}{SUFFIX}.json").read_text()) for n in ("real", "judge"))
    dev, test = (table(data[p], scores[p], judged[p]) for p in ("dev", "test"))
    d = np.concatenate(dev)
    combined, weights = fit(d[:, 1:], d[:, 0])
    rules = {name: (lambda x, i=i: x[:, i + 1]) for i, name in enumerate(FEATURES)}
    rules["combined"] = lambda x: combined(x[:, 1:])
    flat, out = np.concatenate(test), {}
    for name, f in rules.items():
        cut = np.quantile(f(d)[d[:, 0] == 0], 0.9)  # flags at most about 10% of good dev sentences
        hit = f(flat) > cut
        out[name] = {"cut": round(float(cut), 3),
                     "auc": with_ci(test, lambda x: auc(x[:, 0], f(x))),
                     "hallucinated_flagged": round(float(hit[flat[:, 0] == 1].mean()), 3),
                     "supported_flagged": round(float(hit[flat[:, 0] == 0].mean()), 3),
                     "precision": round(float(flat[hit, 0].mean()), 3) if hit.any() else None}
    loop = flat[:, FEATURES.index("least_likely_fact") + 1] > -THRESHOLDS[MODEL]
    out["refinement loop's flag"] = {"hallucinated_flagged": round(float(loop[flat[:, 0] == 1].mean()), 3),
                                     "supported_flagged": round(float(loop[flat[:, 0] == 0].mean()), 3),
                                     "precision": round(float(flat[loop, 0].mean()), 3)}
    gain = {n: with_ci(test, lambda x: auc(x[:, 0], rules["combined"](x)) - auc(x[:, 0], rules[n](x)))
            for n in ("perplexity", "words_missing", "judge")}
    save("sentences" + SUFFIX, {"dev_sentences": len(d), "test_sentences": len(flat),
                                "test_hallucinated": int(flat[:, 0].sum()), "rules": out,
                                "combined_minus": gain, "combined_weights": weights})


if __name__ == "__main__":
    {"judge": judge, "report": report}[sys.argv[1]]()
