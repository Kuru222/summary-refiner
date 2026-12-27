"""BARTScore (Yuan et al., 2021): mean log P(summary | source) under BART."""
from pathlib import Path

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

DEFAULT = Path(__file__).resolve().parents[1] / "models" / "bart"


class BartScorer:
    def __init__(self, path=DEFAULT):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = BartForConditionalGeneration.from_pretrained(str(path), dtype=torch.float32)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def score(self, source, summaries):
        n = len(summaries)
        src = self.tok([source] * n, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        tgt = self.tok(summaries, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(self.device)
        labels = tgt["input_ids"].masked_fill(tgt["attention_mask"] == 0, -100)
        lp = self.model(**src, labels=labels).logits.log_softmax(-1)
        keep = labels != -100
        token = lp.gather(-1, labels.clamp(min=0)[..., None])[..., 0] * keep
        return (token.sum(1) / keep.sum(1)).tolist()
