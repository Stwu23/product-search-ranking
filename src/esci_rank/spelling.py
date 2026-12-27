"""Correct misspelled query words, using only the words in the product catalogue.

A noisy-channel model. For each query word it weighs two things: how likely each
known word is next to the other words of the query, and how likely a typing mistake
is. Context matters: "acon trampoline" must not become "icon trampoline", although no
title contains the brand Acon and many contain "icon".
"""

import math
import re
from collections import defaultdict

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
WORD = re.compile(r"(?<![a-z0-9])[a-z]{4,}(?![a-z0-9])", re.IGNORECASE)


def title_words(titles) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", " ".join(titles).lower()))


def has_unknown_word(query: str, known: set[str]) -> bool:
    """A word of four or more letters that is in no training title: mostly typos and rare names."""
    return any(word not in known for word in re.findall(r"[a-z]{4,}", query))


def _deletions(word: str) -> set[str]:
    """The word itself and every version with one letter missing."""
    return {word} | {word[:i] + word[i + 1 :] for i in range(len(word))}


def one_edit_apart(a: str, b: str) -> bool:
    """One letter dropped, added or replaced, or two neighbouring letters swapped."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1 :] == b[i + 1 :] or (a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :])
    long, short = (a, b) if len(a) > len(b) else (b, a)
    return long[i + 1 :] == short[i:]


class Speller:
    def __init__(self, titles, typo_rate: float = 0.2, min_titles: int = 5, ratio: float = 10.0,
                 smoothing: float = 20.0):
        """typo_rate: how often a word is assumed to be misspelled. Higher corrects more.
        min_titles: a word is a possible correction only if this many titles contain it.
        ratio: it must also be this many times as common as the word it replaces. In long
        queries the context alone would otherwise turn "processor" into "professor"."""
        self.typo_rate, self.ratio, self.smoothing = typo_rate, ratio, smoothing
        rows = defaultdict(list)
        count = 0
        for row, title in enumerate(titles):
            count += 1
            for token in set(TOKEN.findall(title.lower())):
                rows[token].append(row)
        self.titles = count
        self.rows = {token: np.asarray(r, dtype=np.int32) for token, r in rows.items()}
        self.near = defaultdict(list)
        for token, r in self.rows.items():
            if len(r) >= min_titles and len(token) >= 4 and token.isalpha():
                for key in _deletions(token):
                    self.near[key].append(token)

    def candidates(self, word: str) -> list[str]:
        """Known words one edit away. Two such words always share a one-letter deletion."""
        found = {known for key in _deletions(word) for known in self.near.get(key, ())}
        return sorted(known for known in found if one_edit_apart(word, known))

    def _log_fit(self, word: str, context: list[str]) -> float:
        """log P(word) + sum of log P(context word | word), from titles that contain both."""
        rows = self.rows.get(word, np.empty(0, dtype=np.int32))
        fit = math.log((len(rows) + 0.5) / self.titles)
        for other in context:
            other_rows = self.rows.get(other)
            if other_rows is None:
                continue  # unknown to every candidate alike
            small, large = sorted((rows, other_rows), key=len)
            at = np.searchsorted(large, small)
            both = int(np.count_nonzero(large[np.minimum(at, len(large) - 1)] == small)) if len(small) else 0
            fit += math.log((both + self.smoothing * len(other_rows) / self.titles) / (len(rows) + self.smoothing))
        return fit

    def correct_word(self, word: str, context: list[str]) -> str:
        least = self.ratio * len(self.rows.get(word, ()))
        # A plural is not a mistake.
        options = [known for known in self.candidates(word)
                   if len(self.rows[known]) >= least and known != word + "s" and word != known + "s"]
        if not options:
            return word
        # About 54 different single mistakes are possible per letter.
        change = math.log(self.typo_rate / (54 * len(word)))
        best = max(options, key=lambda known: (self._log_fit(known, context), known))
        keep = math.log(1 - self.typo_rate) + self._log_fit(word, context)
        return best if self._log_fit(best, context) + change > keep else word

    def correct(self, query: str) -> str:
        """Each word of four or more letters is checked on its own, given the others."""
        tokens = TOKEN.findall(query.lower())

        def fix(match: re.Match) -> str:
            word = match.group().lower()
            context = [t for t in dict.fromkeys(tokens) if t != word]
            fixed = self.correct_word(word, context)
            return match.group() if fixed == word else fixed

        return WORD.sub(fix, query)
