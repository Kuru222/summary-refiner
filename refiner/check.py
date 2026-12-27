"""Ask the model, sentence by sentence, whether the article supports a summary.

Likelihood misses fluent hallucinations; this direct question catches more of
them. See benchmarks/sentences.py for how well it does.
"""
import re

import torch

ASK = ("Article:\n{}\n\nCheck the sentence below against the article. Is every detail in it stated in the article? "
       "Answer Yes or No.\n\nSentence: @@")

# Below this P(Yes) a sentence is reported. Chosen on 100 RAGTruth development
# articles so that about 10% of supported sentences are reported by mistake.
SUPPORT = {"qwen": 0.651, "smollm2": 0.245}


def sentences(text):
    """(start, end) of each sentence with at least three words."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])|\n+|$", text):
        if len(re.findall(r"\w+", text[start:m.start()])) >= 3:
            out.append((start, m.start()))
        start = m.end()
    return out


@torch.inference_mode()
def supported(llm, article, claims):
    """P(Yes) for each claim; the article is read once."""
    text = llm.tok.apply_chat_template([{"role": "user", "content": ASK.format(article)}],
                                       tokenize=False, add_generation_prompt=True)
    head, tail = text.rsplit("@@", 1)
    encode = lambda t: llm.tok(t, add_special_tokens=False)["input_ids"]
    yes, no = encode("Yes")[0], encode("No")[0]
    prefix = torch.tensor([encode(head.rstrip(" "))], device=llm.device)
    # Models without grouped attention heads need far more cache memory per copy.
    batch = 16 if llm.model.config.num_key_value_heads <= 4 else 4
    out = []
    for i in range(0, len(claims), batch):
        rows = [encode(" " + c.replace("\n", " ").strip() + tail) for c in claims[i:i + batch]]
        if i == 0:
            _, cache = llm._read(prefix)
            cache.batch_repeat_interleave(batch)
        rows += [rows[-1]] * (batch - len(rows))  # keep the batch size of the cache
        size = max(map(len, rows))
        ids = torch.tensor([r + [0] * (size - len(r)) for r in rows], device=llm.device)
        mask = torch.tensor([[1] * (prefix.shape[1] + len(r)) + [0] * (size - len(r)) for r in rows],
                            device=llm.device)
        hidden = llm.model.model(ids, attention_mask=mask, cache=cache, use_cache=True).last_hidden_state
        last = hidden[torch.arange(batch), torch.tensor([len(r) - 1 for r in rows])]
        logits = llm.model.lm_head(last).float()
        out += torch.sigmoid(logits[:, yes] - logits[:, no]).tolist()[:len(claims) - i]
        cache.crop(-size)
    return out


def unsupported(llm, article, summary):
    """[(sentence, P(Yes))] for each sentence the article does not seem to support."""
    claims = [summary[s:e] for s, e in sentences(summary)]
    limit = SUPPORT[llm.name]
    return [(c, p) for c, p in zip(claims, supported(llm, article, claims)) if p < limit]
