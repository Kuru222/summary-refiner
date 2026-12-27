"""Real hallucinations: RAGTruth summaries by six LLMs, with the hallucinated
words marked by people (Niu et al., 2024).

    python -m benchmarks.real score | bart | report | repair | repair-report

Fixed before any result was seen:
  * articles that are also in SummEval are dropped;
  * development data is a sample of 100 articles from RAGTruth's train split,
    used only to choose alternative word thresholds; every reported number is
    from RAGTruth's own test split;
  * the refinement loop runs unchanged, with the threshold chosen on SummEval;
  * the baseline to beat is "this name or number is not in the article".
"""
import json
import random
import re
import sys

import numpy as np
from scipy.stats import rankdata

from .common import MODEL, ROOT, SUFFIX, save, summeval

CACHE = ROOT / "data" / "cache"


def squash(text):
    return re.sub(r"\W+", "", text.lower())


def load():
    """{'dev': [...], 'test': [...]}; each item is one article with its summaries."""
    folder = ROOT / "data" / "ragtruth"
    read = lambda name: [json.loads(x) for x in open(folder / f"{name}.jsonl", encoding="utf-8")]
    seen = [squash(d["text"]) for d in summeval()]
    sources = {s["source_id"]: s["source_info"] for s in read("source_info") if s["task_type"] == "Summary"}
    split = {"train": {}, "test": {}}
    for r in read("response"):
        if r["source_id"] in sources and r["quality"] == "good":
            split[r["split"]].setdefault(r["source_id"], []).append(r)
    out = {}
    for name, part in (("dev", "train"), ("test", "test")):
        ids = [i for i in sorted(split[part]) if not any(squash(sources[i])[200:320] in t for t in seen)]
        if name == "dev":
            ids = random.Random(0).sample(ids, 100)
        out[name] = [{"id": i, "text": sources[i], "summaries": split[part][i]} for i in ids]
    return out


def score_all():
    from refiner import LLM, score
    llm, out = LLM(), {}
    for name, articles in load().items():
        out[name] = [[{"perplexity": s.perplexity, "weighted_perplexity": s.weighted_perplexity,
                       "grounding": s.grounding,
                       "words": [(w.word.start, w.word.end, w.word.kind, w.cond, w.prior) for w in s.words]}
                      for s in score(llm, a["text"], [r["response"] for r in a["summaries"]])] for a in articles]
        print(name, len(articles), flush=True)
    CACHE.mkdir(exist_ok=True)
    (CACHE / f"real{SUFFIX}.json").write_text(json.dumps(out))


def bart_all():
    from refiner.bartscore import BartScorer
    model = BartScorer()
    CACHE.mkdir(exist_ok=True)
    (CACHE / "real_bart.json").write_text(json.dumps(
        [model.score(a["text"], [r["response"] for r in a["summaries"]]) for a in load()["test"]]))


def auc(y, score):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    ranks = rankdata(score)
    return (ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def with_ci(rows, stat, n=300):
    """Statistic with a 95% interval from resampling articles."""
    rng = np.random.default_rng(0)
    flat = lambda pick: np.concatenate([rows[i] for i in pick])
    boot = [stat(flat(rng.integers(len(rows), size=len(rows)))) for _ in range(n)]
    return {"value": round(float(stat(flat(range(len(rows))))), 3),
            "ci95": [round(float(x), 3) for x in np.nanpercentile(boot, [2.5, 97.5])]}


def words_of(articles, scores):
    """One row per word: hallucinated, is a fact, cond, prior, missing from the article."""
    out = []
    for a, ss in zip(articles, scores):
        vocab = set(re.findall(r"\w+", a["text"].lower()))
        rows = []
        for r, s in zip(a["summaries"], ss):
            for start, end, kind, cond, prior in s["words"]:
                bad = any(start < l["end"] and end > l["start"] for l in r["labels"])
                parts = re.findall(r"\w+", r["response"][start:end].lower())
                rows.append((bad, kind == "fact", cond, prior, not set(parts) <= vocab))
        out.append(np.array(rows, float))
    return out


def rates(w, flagged):
    return {"hallucinated_flagged": round(float(flagged[w[:, 0] == 1].mean()), 3),
            "supported_flagged": round(float(flagged[w[:, 0] == 0].mean()), 3),
            "precision": round(float(w[flagged, 0].mean()), 3) if flagged.any() else None}


def report():
    from refiner.loop import THRESHOLDS
    data, scores = load(), json.loads((CACHE / f"real{SUFFIX}.json").read_text())
    test, ts = data["test"], scores["test"]
    bart = json.loads((CACHE / "real_bart.json").read_text())

    # Which summaries contain a hallucination? Higher = more suspicious.
    def lowest(s, fact):
        return -min((w[3] for w in s["words"] if w[2] == "fact" or not fact), default=0)
    metrics = {"perplexity": lambda s, r, a, b: s["perplexity"],
               "weighted_perplexity": lambda s, r, a, b: s["weighted_perplexity"],
               "grounding": lambda s, r, a, b: -s["grounding"],
               "least_likely_fact": lambda s, r, a, b: lowest(s, True),
               "least_likely_word": lambda s, r, a, b: lowest(s, False),
               "BARTScore": lambda s, r, a, b: -b,
               "facts_missing_from_article": lambda s, r, a, b: missing(s, r, a),
               "length (control)": lambda s, r, a, b: len(r["response"])}

    def missing(s, r, a):
        vocab = set(re.findall(r"\w+", a["text"].lower()))
        return sum(not set(re.findall(r"\w+", r["response"][w[0]:w[1]].lower())) <= vocab
                   for w in s["words"] if w[2] == "fact")
    summary = {}
    for name, f in metrics.items():
        rows = [np.array([(bool(r["labels"]), f(s, r, a, b)) for r, s, b in zip(a["summaries"], ss, bb)], float)
                for a, ss, bb in zip(test, ts, bart)]
        summary[name] = with_ci(rows, lambda x: auc(x[:, 0], x[:, 1]))

    # Which words are hallucinated?
    words = words_of(test, ts)
    dev = np.concatenate(words_of(data["dev"], scores["dev"]))
    all_words = np.concatenate(words)
    facts = all_words[all_words[:, 1] == 1]
    df = dev[dev[:, 1] == 1]
    grid = np.arange(-20, -0.25, 0.25)
    tuned = float(max(grid, key=lambda t: (df[df[:, 0] == 1, 2] < t).mean() - (df[df[:, 0] == 0, 2] < t).mean()))
    keep = lambda x: x[x[:, 1] == 1]
    word = {
        "auc_all_words": with_ci(words, lambda x: auc(x[:, 0], -x[:, 2])),
        "auc_all_words_minus_prior": with_ci(words, lambda x: auc(x[:, 0], x[:, 3] - x[:, 2])),
        "auc_facts": with_ci(words, lambda x: auc(keep(x)[:, 0], -keep(x)[:, 2])),
        "auc_facts_missing_from_article": with_ci(words, lambda x: auc(keep(x)[:, 0], keep(x)[:, 4])),
        "facts_at_loop_threshold": {"threshold": THRESHOLDS[MODEL], **rates(facts, facts[:, 2] < THRESHOLDS[MODEL])},
        "facts_at_dev_threshold": {"threshold": tuned, **rates(facts, facts[:, 2] < tuned)},
        "facts_missing_from_article": rates(facts, facts[:, 4] == 1)}

    spans = {"spans": 0, "contain_a_fact": 0, "caught_at_loop_threshold": 0, "caught_at_dev_threshold": 0,
             "caught_by_missing_from_article": 0}
    for a, ss in zip(test, ts):
        vocab = set(re.findall(r"\w+", a["text"].lower()))
        for r, s in zip(a["summaries"], ss):
            for l in r["labels"]:
                inside = [w for w in s["words"] if w[2] == "fact" and w[0] < l["end"] and w[1] > l["start"]]
                spans["spans"] += 1
                spans["contain_a_fact"] += bool(inside)
                spans["caught_at_loop_threshold"] += any(w[3] < THRESHOLDS[MODEL] for w in inside)
                spans["caught_at_dev_threshold"] += any(w[3] < tuned for w in inside)
                spans["caught_by_missing_from_article"] += any(
                    not set(re.findall(r"\w+", r["response"][w[0]:w[1]].lower())) <= vocab for w in inside)
    n = [bool(r["labels"]) for a in test for r in a["summaries"]]
    save("real_detection" + SUFFIX, {"articles": len(test), "summaries": len(n), "with_hallucination": sum(n),
                                     "summary_auc": summary, "word_level": word, "span_level": spans})


def repair_cases(n=100):
    cases = [(a["text"], r) for a in load()["test"] for r in a["summaries"] if r["labels"]]
    return random.Random(1).sample(cases, n)


def repair():
    from refiner import LLM, refine
    from refiner.loop import room
    from .repair import UNGUIDED
    llm, out = LLM(), []
    for text, r in repair_cases():
        s = r["response"]
        out.append({"id": r["id"], "before": s, "labels": r["labels"],
                    "loop": [x for x in refine(llm, text, s) if x.accepted][-1].summary,
                    "unguided": llm.generate(UNGUIDED.format(text, s), room(llm, s))})
        if len(out) % 20 == 0:
            print(len(out), flush=True)
    CACHE.mkdir(exist_ok=True)
    (CACHE / f"real_repair{SUFFIX}.json").write_text(json.dumps(out))


def repair_report():
    """There is no single right answer here, so nothing below proves a repair is
    correct. 'marked text gone' only says the marked words no longer appear."""
    from refiner.bartscore import BartScorer
    bart, out = BartScorer(), json.loads((CACHE / f"real_repair{SUFFIX}.json").read_text())
    texts, result = [t for t, _ in repair_cases()], {"cases": len(out)}
    for m in ("loop", "unguided"):
        rows = []
        for text, o in zip(texts, out):
            old, new = o["before"], o[m]
            a, b = set(re.findall(r"\w+", old.lower())), set(re.findall(r"\w+", new.lower()))
            before, after = bart.score(text, [old])[0], bart.score(text, [new])[0]
            gone = np.mean([squash(l["text"]) not in squash(new) for l in o["labels"]])
            rows.append((squash(new) != squash(old), gone, len(a & b) / len(a),
                         len(new.split()) / len(old.split()), after - before))
        result[m] = dict(zip(("changed", "marked_text_gone", "original_words_kept", "length_ratio",
                              "bartscore_change"), np.round(np.mean(rows, 0), 3).tolist()))
    save("real_repair" + SUFFIX, result)


if __name__ == "__main__":
    {"score": score_all, "bart": bart_all, "report": report, "repair": repair,
     "repair-report": repair_report}[sys.argv[1]]()
