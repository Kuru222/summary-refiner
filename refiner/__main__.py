"""python -m refiner article.txt [--summary draft.txt]"""
import argparse
import sys
from pathlib import Path

from .check import unsupported
from .llm import LLM
from .loop import refine


def main():
    p = argparse.ArgumentParser(prog="refiner", description="Summarise an article, then check and repair the summary.")
    p.add_argument("article", type=Path)
    p.add_argument("--summary", type=Path, help="check this draft instead of writing one")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--threshold", type=float, help="flag facts below this log-probability")
    p.add_argument("--model", help="folder in models/ (default: qwen)")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    source = a.article.read_text(encoding="utf-8").strip()
    draft = a.summary.read_text(encoding="utf-8").strip() if a.summary else None
    if not source or draft == "":
        p.error("the article and the summary must not be empty")
    llm = LLM(a.model)
    steps = refine(llm, source, draft, a.threshold, a.rounds)
    for i, s in enumerate(steps):
        print(f"--- {'draft' if i == 0 else f'revision {i}'}{'' if s.accepted else ' (rejected: scored worse or changed too much)'}")
        print(s.summary)
        print(f"weighted perplexity {s.score.weighted_perplexity:.2f} | grounding {s.score.grounding:.2f}"
              f" | suspicious: {', '.join(s.flags) or 'none'}\n")
    final = [s for s in steps if s.accepted][-1].summary
    print("=== final\n" + final)
    print("\n=== sentences the article may not support")
    doubtful = unsupported(llm, source, final)
    for sentence, p in doubtful:
        print(f"- {sentence}  (support {p:.0%})")
    if not doubtful:
        print("none flagged")
    print("\nNote: this check misses most real hallucinations and raises false alarms. "
          "Compare important facts with the article yourself.")


if __name__ == "__main__":
    main()
