# Summary Refiner

Scores a summary against its source article without a reference summary, flags
names and numbers the source does not seem to support, and asks a local language
model to correct them. Everything runs on one 8 GB GPU with a small open model.

## Findings in short

Tested with two unrelated models (Qwen2.5-1.5B and SmolLM2-1.7B), which agreed closely.

- **Works:** perplexity tracks expert ratings of factual consistency better than ROUGE,
  BLEU or BARTScore on SummEval (0.45 and 0.46, against 0.25 or lower).
- **Works only on artificial errors:** 82% and 84% of planted wrong names and numbers
  are flagged.
- **Does not work on real hallucinations:** the loop flags 7 and 8 of 243 spans that
  people marked in LLM-written summaries. Real hallucinations are fluent and plausible,
  so a likelihood score does not find them surprising.
- **Partial improvement:** asking Qwen whether the article supports each sentence catches
  37% of hallucinated sentences, against 22% for perplexity at a similar false-alarm
  rate. The same question did not help SmolLM2.

Do not use this tool to certify that a summary is correct.

## Setup

Tested on Windows 11 with Python 3.13 and an 8 GB NVIDIA GPU. In PowerShell:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/qwen
```

The model is 3.1 GB. On Windows, `pip` may install PyTorch without GPU support; if so,
install the CUDA version from pytorch.org. Without a GPU it falls back to the CPU, which
is untested and will be slow.

## Run it

```
python -m refiner examples/article.txt
python -m refiner examples/article.txt --summary examples/wrong_summary.txt
python -m unittest        # 16 tests; 9 are skipped without the Qwen model
```

The models and datasets are not in this repository. Only the benchmarks need these:

```
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --exclude "onnx/*" --local-dir models/smollm2
hf download facebook/bart-large-cnn config.json generation_config.json merges.txt tokenizer.json vocab.json model.safetensors --local-dir models/bart
hf download mteb/summeval --repo-type dataset --local-dir data/download
move data/download/data/*.parquet data/summeval.parquet
```

Also put `response.jsonl` and `source_info.jsonl` from the `dataset` folder of
[RAGTruth](https://github.com/ParticleMedia/RAGTruth) in `data/ragtruth`. Add
`--model smollm2` to use the second model.

## How it works

1. **Likelihood.** The model gives log P(token | article, earlier tokens) for each
   summary token. Unsupported details tend to be improbable.
2. **Weighted perplexity.** Names, numbers and dates weigh 3, other content words 1,
   stop-words 0.2. These weights were set by hand.
3. **Grounding.** The same likelihood minus the likelihood without the article, meant
   to cancel out the advantage of generic wording ("likelihood bias").
4. **Flagging.** A name or number with log-probability below -9.75 is suspicious.
5. **Refinement.** The flagged words go back to the model for correction. A revision
   is kept only if its weighted perplexity improves and it is a small edit; otherwise
   copying the whole article would win, because copied text is very likely. If the
   rewrite is rejected, names or numbers from the article are tried in the flagged
   position and the most likely one is kept. At most three rounds.
6. **Sentence check.** The model is asked whether the article supports each sentence of
   the final summary, and doubtful sentences are listed. It does not edit them.
7. **Long documents.** `score_chunked` scores against overlapping 2,000-token pieces
   and keeps each token's best-supported score.

## Measured results

Tables are for Qwen unless a column says otherwise.

### Real hallucinations (RAGTruth)

894 summaries of 149 articles written by GPT-4, GPT-3.5, Mistral and Llama-2, 203 of
them with hallucinations marked word by word by people. Articles also in SummEval were
dropped, and the analysis was written before any result was seen.

Which summaries contain a hallucination? (AUC: 0.5 is guessing, 1 is perfect)

| Score | Qwen | 95% interval | SmolLM2 |
|---|---|---|---|
| Perplexity | **0.65** | 0.61 to 0.69 | **0.65** |
| Weighted perplexity | 0.64 | 0.60 to 0.68 | 0.64 |
| BARTScore (no Qwen or SmolLM2) | 0.62 | 0.59 to 0.66 | |
| Count of facts missing from the article (no model) | 0.59 | 0.55 to 0.64 | |
| Grounding | 0.58 | 0.53 to 0.62 | 0.58 |
| Least likely fact | 0.53 | 0.49 to 0.57 | 0.55 |

Which of the 243 marked spans are caught? Only 171 contain a name or number at all.

| Flagging rule | Qwen | SmolLM2 | Supported facts flagged |
|---|---|---|---|
| Loop threshold (-9.75, from planted errors) | 7 | 8 | 1% |
| Name or number missing from the article (no model) | 67 | 67 | 4% |
| Threshold re-chosen on 100 RAGTruth articles (-0.75) | 120 | 132 | 23% |

The simple rule is far better than the loop's. Lowering the threshold catches more, but
only about 5% of what it then flags is hallucinated.

Repair of 100 summaries with real hallucinations:

| | Summaries changed | Marked text gone |
|---|---|---|
| Loop, Qwen | 7 | 1% |
| Loop, SmolLM2 | 19 | 3% |
| Just asking, Qwen | 49 | 14.5% |
| Just asking, SmolLM2 | 43 | 7% |

"Gone" also counts rewording, so it overstates real fixes. In a sample of edits read by
the AI assistant that built this (not a human rating), most removed openings such as
"Sure! Here's the summary" or changed wording that was not marked as wrong. Swaps can
also insert new unsupported details: one changed an unsupported "7.5 sacks" to "2.5".

### Sentence check on real hallucinations

4,944 sentences from the same RAGTruth test summaries, 262 of them hallucinated.
Thresholds were set on the 100 development articles to flag about 10% of good sentences.

| Method | Qwen AUC | Caught | Good ones flagged | SmolLM2 AUC | Caught | Good ones flagged |
|---|---|---|---|---|---|---|
| Asking about each sentence | **0.77** | **37%** | 8% | 0.64 | 20% | 8% |
| Sentence perplexity | 0.69 | 22% | 9% | 0.68 | 20% | 9% |
| All signals combined | 0.76 | 40% | 10% | **0.72** | **36%** | 10% |
| Refinement loop's flag | | 4% | 2% | | 4% | 4% |

- With Qwen, only 20% of flagged sentences are really hallucinated, and 63% are missed.
- Going from the loop's 4% to 37% mixes two changes: a threshold that allows more false
  alarms, and a better question. Perplexity with a similar threshold already reaches 22%.
- Combining signals beat perplexity clearly for Qwen (AUC +0.08, interval 0.04 to 0.11)
  but not for SmolLM2 (+0.03, interval -0.01 to 0.07).
- The test articles had already been used once, for the results above, though nothing here
  was tuned on them.

### Agreement with experts (SummEval, 100 articles x 16 systems)

Mean within-article Spearman correlation; the 95% interval is for consistency.

| Metric | Consistency | 95% interval | Relevance | Coherence | Fluency |
|---|---|---|---|---|---|
| Perplexity | **0.45** | 0.41 to 0.49 | 0.31 | 0.35 | **0.37** |
| Weighted perplexity | 0.43 | 0.38 to 0.47 | 0.32 | 0.35 | 0.35 |
| Grounding | 0.25 | 0.20 to 0.30 | 0.09 | 0.20 | 0.20 |
| BARTScore | 0.25 | 0.20 to 0.30 | **0.32** | **0.49** | 0.25 |
| ROUGE-1 | 0.18 | 0.13 to 0.22 | 0.29 | 0.19 | 0.15 |
| ROUGE-2 | 0.17 | 0.12 to 0.22 | 0.21 | 0.16 | 0.15 |
| ROUGE-L | 0.18 | 0.12 to 0.23 | 0.25 | 0.21 | 0.15 |
| BLEU | 0.11 | 0.05 to 0.16 | 0.21 | 0.24 | 0.13 |

Likelihood beats the other metrics on factual consistency. **Neither the fact
weighting nor the bias correction improved on plain perplexity.**

### Planted errors

One name or number in a human summary is swapped for another from the same article.
The threshold was chosen on articles 0-49; results are from articles 50-99.

- 82% of planted errors flagged; 3% of original facts flagged (180 cases).
- The corrupted copy scored worse in 98% (perplexity) and 96% (weighted) of cases.

| Repair, 79 cases | Right fact restored | Error removed | Original words kept | Grew by over 50% |
|---|---|---|---|---|
| Refinement loop | **66%** (52) | **82%** (65) | **96%** | **0%** |
| Loop without one-word swaps | 41% (32) | 52% (41) | 96% | 0% |
| Just asking the model to check | 52% (41) | 70% (55) | 77% | 34% |

With SmolLM2 the loop restored 66%, against 37% for just asking.

Read these with care:

- The swap step suits this test: planted errors are themselves one-word swaps from the
  same article, and the gain does not carry over to real hallucinations (above).
- With Qwen's 79 cases, the gap in facts restored (52 against 41) is suggestive, not
  conclusive.
- The small-edit guard and the swap step were added after seeing an earlier run on
  these same cases, so this is not a fully independent test.

### Long documents

The right article is buried among unrelated ones; a true summary is compared with a
copy containing one planted error (20 cases; 10 at 100K).

| Document | Start | Middle | End |
|---|---|---|---|
| 4K tokens, read whole | 2.20 | 1.82 | 1.96 |
| 30K tokens, read whole | 2.02 | 1.65 | 2.08 |
| 30K tokens, in pieces | | 2.38 | |
| 100K tokens, in pieces | | 2.27 | |

Values are grounding of the true summary (2.33 with the article alone). It dips in the
middle, consistent with "lost in the middle", but the true summary still won every
comparison, so this test is too easy to show a loss of accuracy. Scores in pieces take
a maximum over pieces, which inflates them slightly. Unrelated articles repeat beyond
about 45K tokens. Repair was not tested on long documents.

## Limitations

- Two small models, English news only. Not tested: Llama-3 or Mistral as the scorer,
  larger models, vLLM, Eval4NLP.
- Real hallucinations are mostly missed, so "nothing flagged" does not mean correct.
- Only names, numbers and dates are flagged, not wrong relationships or claims.
- The model scores its own revisions, which can favour its own style. Examples of
  successes and failures are in `results/repair.json`.

## Reproduce

```
python -m benchmarks.correlation llm        # then bart, reference, report
python -m benchmarks.repair detect          # then fix
python -m benchmarks.long_context
python -m benchmarks.real score            # then bart, report, repair, repair-report
python -m benchmarks.sentences judge       # then report
```

For the second model, first set `$env:REFINER_MODEL = "smollm2"`. Run these one at a time: two models at once ran out of memory on a 16 GB laptop.

## Credits

Data: [SummEval](https://github.com/Yale-LILY/SummEval) and
[RAGTruth](https://github.com/ParticleMedia/RAGTruth). Metric compared against:
[BARTScore](https://github.com/neulab/BARTScore). Built with the help of an AI assistant.
