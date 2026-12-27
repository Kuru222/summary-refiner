"""How well does each metric agree with expert ratings on SummEval?

    python -m benchmarks.correlation llm | bart | reference | report
The first three each cache their scores, so they can be run separately.
"""
import sys
import json

import numpy as np
from scipy.stats import kendalltau, rankdata

from .common import RESULTS, SUFFIX, save, summeval

HUMAN = ("consistency", "relevance", "coherence", "fluency")


def llm(docs):
    from refiner import LLM, score
    model, out = LLM(), {k: [] for k in ("perplexity", "weighted_perplexity", "grounding")}
    for d in docs:
        s = score(model, d["text"], d["machine_summaries"])
        for k in out:
            sign = 1 if k == "grounding" else -1  # higher is better for every metric
            out[k].append([sign * getattr(x, k) for x in s])
    return out


def bart(docs):
    from refiner.bartscore import BartScorer
    model = BartScorer()
    return {"BARTScore": [model.score(d["text"], d["machine_summaries"]) for d in docs]}


def reference(docs):
    import sacrebleu
    from rouge_score import rouge_scorer
    kinds = ["rouge1", "rouge2", "rougeL"]
    scorer = rouge_scorer.RougeScorer(kinds, use_stemmer=True)
    out = {"ROUGE-1": [], "ROUGE-2": [], "ROUGE-L": [], "BLEU": []}
    for d in docs:
        rows = [scorer.score_multi(d["human_summaries"], s) for s in d["machine_summaries"]]
        for name, kind in zip(out, kinds):
            out[name].append([r[kind].fmeasure for r in rows])
        out["BLEU"].append([sacrebleu.sentence_bleu(s, d["human_summaries"]).score for s in d["machine_summaries"]])
    return out


def per_document(metric, human):
    """Spearman correlation within each document; NaN where ratings are all equal."""
    out = []
    for m, h in zip(metric, human):
        a, b = rankdata(m), rankdata(h)
        out.append(np.corrcoef(a, b)[0, 1] if a.std() and b.std() else np.nan)
    return np.array(out)


def report(docs):
    rng = np.random.default_rng(0)
    metrics = {}
    for part in ("llm" + SUFFIX, "bart", "reference"):
        metrics |= json.loads((RESULTS / f"scores_{part}.json").read_text())
    metrics["length (control)"] = [[len(s.split()) for s in d["machine_summaries"]] for d in docs]
    table = {}
    for name, values in metrics.items():
        table[name] = {}
        for h in HUMAN:
            human = [d[h] for d in docs]
            rho = per_document(values, human)
            boot = [np.nanmean(rng.choice(rho, len(rho))) for _ in range(1000)]
            table[name][h] = {
                "summary_spearman": round(float(np.nanmean(rho)), 3),
                "ci95": [round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5])],
                "system_kendall": round(float(kendalltau(np.mean(values, 0), np.mean(human, 0))[0]), 3)}
    save("correlation" + SUFFIX, table)


if __name__ == "__main__":
    task, docs = sys.argv[1], summeval()
    if task == "report":
        report(docs)
    else:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"scores_{task}{SUFFIX if task == 'llm' else ''}.json").write_text(json.dumps({"llm": llm, "bart": bart, "reference": reference}[task](docs)))
        print("done", task)
