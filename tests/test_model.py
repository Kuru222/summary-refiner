"""Needs the Qwen model in models/qwen; skipped without it."""
import unittest

import torch

from refiner import LLM, refine, score, score_chunked, unsupported
from refiner.check import supported
from refiner.llm import MODELS
from refiner.scorer import SUMMARISE

ARTICLE = ("Alice Moore, 54, was elected mayor of Leeds on Tuesday with 61 percent of the vote, beating Daniel Price. "
           "She promised to build 3,000 homes and to reopen the city library, which closed in 2019.")
GOOD = "Alice Moore was elected mayor of Leeds with 61 percent of the vote."
BAD = "Alice Moore was elected mayor of Leeds with 97 percent of the vote."


@unittest.skipUnless((MODELS / "qwen").is_dir(), "models/qwen not downloaded")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.llm = LLM()

    def test_cached_batch_matches_plain_forward_pass(self):
        texts, prompt = [GOOD, "A longer one: " + BAD], SUMMARISE.format(ARTICLE)
        for text, (got, _) in zip(texts, self.llm.logprobs(prompt, texts)):
            head = self.llm.chat_ids(prompt)
            ids = torch.tensor([head + self.llm.tok(text)["input_ids"]], device=self.llm.device)
            with torch.inference_mode():
                lp = self.llm.model(ids).logits[0, :-1].float().log_softmax(-1)
            want = lp.gather(-1, ids[0, 1:, None])[len(head) - 1:, 0]
            self.assertEqual(len(got), len(want))
            self.assertLess(abs(sum(got) - want.sum().item()) / len(got), 0.1)  # bfloat16 rounding

    def test_reading_in_blocks_changes_nothing(self):
        prompt = SUMMARISE.format(ARTICLE)
        whole, text = sum(self.llm.logprobs(prompt, [GOOD])[0][0]), self.llm.generate(prompt, 40)
        self.llm.block = 17
        try:
            self.assertAlmostEqual(sum(self.llm.logprobs(prompt, [GOOD])[0][0]), whole, delta=1.5)
            self.assertEqual(self.llm.generate(prompt, 15)[:20], text[:20])
        finally:
            del self.llm.block
        self.assertGreater(len(text), 20)

    def test_wrong_number_scores_worse_and_is_flagged(self):
        good, bad = score(self.llm, ARTICLE, [GOOD, BAD])
        self.assertLess(good.weighted_perplexity, bad.weighted_perplexity)
        self.assertGreater(good.grounding, bad.grounding)
        self.assertIn("97", [w.word.text for w in bad.flagged(-6)])

    def test_chunked_equals_plain_on_short_text(self):
        a, b = score(self.llm, ARTICLE, GOOD), score_chunked(self.llm, ARTICLE, GOOD)
        self.assertAlmostEqual(a.weighted_perplexity, b.weighted_perplexity, 4)

    def test_loop_never_returns_a_worse_score(self):
        kept = [s.score.weighted_perplexity for s in refine(self.llm, ARTICLE, BAD) if s.accepted]
        self.assertEqual(kept, sorted(kept, reverse=True))

    def test_wrong_number_is_repaired_without_rewriting(self):
        result = [s for s in refine(self.llm, ARTICLE, BAD) if s.accepted][-1].summary
        self.assertIn("61", result)
        self.assertNotIn("97", result)
        self.assertLess(len(result), 1.5 * len(BAD))

    def test_sentence_check_finds_the_invented_sentence(self):
        invented = "She also promised to abolish all parking fees."
        found = [c for c, _ in unsupported(self.llm, ARTICLE, GOOD + " " + invented)]
        self.assertEqual(found, [invented])

    def test_sentence_check_is_the_same_alone_and_in_batches(self):
        claims = [GOOD, BAD, "The library closed in 2019."] * 7
        batched = supported(self.llm, ARTICLE, claims)
        self.assertEqual(len(batched), 21)
        for claim, p in zip(claims[-3:], batched[-3:]):
            self.assertAlmostEqual(p, supported(self.llm, ARTICLE, [claim])[0], delta=0.05)

    def test_empty_summary_is_rejected(self):
        with self.assertRaises(ValueError):
            score(self.llm, ARTICLE, "")


if __name__ == "__main__":
    unittest.main()
