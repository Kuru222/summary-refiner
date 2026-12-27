import json
import os
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

from refiner.facts import split_words

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


MODEL = os.environ.get("REFINER_MODEL", "qwen")
SUFFIX = "" if MODEL == "qwen" else f"_{MODEL}"


def summeval():
    """100 CNN/DailyMail articles, each with 16 machine summaries rated by
    experts and 11 human-written summaries."""
    return pq.read_table(ROOT / "data" / "summeval.parquet").to_pylist()


def save(name, value):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps(value, indent=2))


def corrupt(summary, source, rng: random.Random):
    """Plant one factual error: replace a name or number with a different one
    from the same article. Returns (corrupted summary, original, planted) or None."""
    facts = [w for w in split_words(summary, source) if w.kind == "fact"]
    pool = {w.text for w in split_words(source, source) if w.kind == "fact"}
    rng.shuffle(facts)
    for w in facts:
        digit = w.text[0].isdigit()
        used = summary.lower()
        options = sorted(p for p in pool if p[0].isdigit() == digit
                         and (digit or (p[0].isupper() and w.text[0].isupper()))
                         and not re.search(rf"\b{re.escape(p.lower())}\b", used))
        if options:
            planted = rng.choice(options)
            return summary[:w.start] + planted + summary[w.end:], w, planted
    return None
