"""A local causal language model: token log-likelihoods and generation."""
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODELS = Path(__file__).resolve().parents[1] / "models"


class LLM:
    block = 1024  # prompt tokens read per forward pass

    def __init__(self, name=None, device=None):
        """`name` is a folder in models/; defaults to $REFINER_MODEL or qwen."""
        self.name = name or os.environ.get("REFINER_MODEL", "qwen")
        path = MODELS / self.name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype).to(self.device).eval()

    def chat_ids(self, user):
        text = self.tok.apply_chat_template([{"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _read(self, ids):
        """Run a prompt in blocks: returns (last logits, cache). Without a fused
        attention kernel, one pass needs memory quadratic in the length."""
        cache = DynamicCache(config=self.model.config)
        for start in range(0, ids.shape[1], self.block):
            out = self.model(ids[:, start:start + self.block], cache=cache, use_cache=True, logits_to_keep=1)
        return out.logits, cache

    @torch.inference_mode()
    def logprobs(self, prompt, continuations):
        """log P(token | prompt, earlier tokens) for each continuation.

        The prompt is run once and its cache shared, so scoring many summaries
        of one document costs little more than scoring one. Returns a list of
        (log-probabilities, character offsets).
        """
        enc = [self.tok(c, add_special_tokens=False, return_offsets_mapping=True) for c in continuations]
        ids = [e["input_ids"] for e in enc]
        if not all(ids):
            raise ValueError("cannot score an empty summary")
        prefix = torch.tensor([self.chat_ids(prompt)], device=self.device)
        first, cache = self._read(prefix)
        n, longest = len(ids), max(map(len, ids))
        if n > 1:
            cache.batch_repeat_interleave(n)

        batch = torch.zeros((n, longest), dtype=torch.long, device=self.device)
        mask = torch.zeros_like(batch)
        for i, row in enumerate(ids):
            batch[i, :len(row)] = torch.tensor(row)
            mask[i, :len(row)] = 1
        full_mask = torch.cat([mask.new_ones(n, prefix.shape[1]), mask], dim=1)
        body = self.model(batch, attention_mask=full_mask, cache=cache).logits
        logits = torch.cat([first.expand(n, 1, -1), body[:, :-1]], dim=1)
        lp = torch.stack([row.float().log_softmax(-1).gather(-1, t[:, None])[:, 0]
                          for row, t in zip(logits, batch)]).cpu()
        return [(lp[i, :len(row)].tolist(), enc[i]["offset_mapping"]) for i, row in enumerate(ids)]

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=160):
        """Greedy, hence deterministic."""
        ids = torch.tensor([self.chat_ids(prompt)], device=self.device)
        _, cache = self._read(ids[:, :-1])
        out = self.model.generate(ids, cache=cache, attention_mask=torch.ones_like(ids), do_sample=False,
                                  temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                  max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
