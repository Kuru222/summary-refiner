"""Split a summary into words and decide how much factual weight each carries."""
import re
from dataclasses import dataclass

WEIGHTS = {"fact": 3.0, "content": 1.0, "stop": 0.2}  # set by hand, not fitted to any data

STOP = frozenset("""a about after again all also am an and any are as at be because been before being
but by can could did do does doing down during each for from had has have having he her here hers him
his how i if in into is it its just may me might more most must my no nor not of off on once only or
other our out over own said same say says she should so some such than that the their them then there
these they this those through to too under until up very was we were what when where which while who
whom why will with would you your 's n't""".split())
NUMBER_WORDS = frozenset("""two three four five six seven eight nine ten eleven twelve twenty thirty
forty fifty sixty seventy eighty ninety hundred thousand million billion dozen first second third
monday tuesday wednesday thursday friday saturday sunday january february march april june july
august september october november december""".split())

WORD = re.compile(r"[^\W_]+(?:[.,:'’-][^\W_]+)*")
SENTENCE_END = re.compile(r"[.!?][\"'”’)]*\s*$|^\s*$|\n\s*$")


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int
    kind: str  # "fact", "content" or "stop"


def proper_nouns(text):
    """Lower-cased words that appear capitalised in the middle of a sentence."""
    return {m.group().lower() for m in WORD.finditer(text)
            if m.group()[0].isupper() and m.group().lower() not in STOP
            and not SENTENCE_END.search(text[:m.start()][-5:])}


def split_words(summary, source=""):
    """Names, numbers and dates are facts. The source helps to recognise names
    in lower-cased summaries and at the start of sentences."""
    names = proper_nouns(summary) | proper_nouns(source)
    words = []
    for m in WORD.finditer(summary):
        low = m.group().lower()
        if any(c.isdigit() for c in low) or low in NUMBER_WORDS or low in names:
            kind = "fact"
        else:
            kind = "stop" if low in STOP else "content"
        words.append(Word(m.group(), m.start(), m.end(), kind))
    return words
