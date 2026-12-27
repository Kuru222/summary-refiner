import random
import unittest

from benchmarks.common import corrupt
from refiner.facts import split_words
from refiner.loop import is_small_edit
from refiner.scorer import combine

SOURCE = "Officials said Alice Moore paid 40 dollars to Bob in Paris on Monday."


def kinds(summary, source=""):
    return {w.text: w.kind for w in split_words(summary, source)}


class FactTests(unittest.TestCase):
    def test_kinds(self):
        k = kinds("The mayor met Alice and gave her 1,200 dollars.")
        self.assertEqual((k["The"], k["mayor"], k["Alice"], k["1,200"]), ("stop", "content", "fact", "fact"))

    def test_first_word_is_not_assumed_to_be_a_name(self):
        self.assertEqual(kinds("Protests spread. Crowds grew.")["Crowds"], "content")

    def test_source_reveals_lowercased_names(self):
        self.assertEqual(kinds("moore paid bob", SOURCE)["moore"], "fact")

    def test_offsets(self):
        s = "It cost $3.5 million, Bob's aide said."
        for w in split_words(s):
            self.assertEqual(s[w.start:w.end], w.text)

    def test_corrupt_changes_one_word(self):
        clean = "Yesterday Alice paid 40 dollars."
        bad, w, planted = corrupt(clean, SOURCE, random.Random(0))
        self.assertNotEqual(bad, clean)
        self.assertEqual(clean[:w.start] + planted + clean[w.end:], bad)


class GuardTests(unittest.TestCase):
    def test_small_edit(self):
        old = "Alice Moore paid 97 dollars to Bob."
        self.assertTrue(is_small_edit(old, "Alice Moore paid 40 dollars to Bob."))
        self.assertFalse(is_small_edit(old, SOURCE + " " + old))  # bloated copy
        self.assertFalse(is_small_edit(old, "Someone else won a prize yesterday."))


class CombineTests(unittest.TestCase):
    def test_weights_and_words(self):
        # "Hi" is content (1), "Bob" is a fact known from the source (3), split in two tokens
        s = combine("Hi Bob", "then Bob left", [-1, -2, -3], [-1, -5, -4], [(0, 2), (2, 4), (4, 6)])
        self.assertAlmostEqual(s.grounding, (0 + 3 * 3 + 3 * 1) / 7)
        self.assertEqual([(w.word.text, w.cond) for w in s.words], [("Hi", -1), ("Bob", -5)])
        self.assertEqual([w.word.text for w in s.flagged(-4)], ["Bob"])
        self.assertAlmostEqual(s.perplexity, 2.718281828 ** 2, 5)


if __name__ == "__main__":
    unittest.main()
