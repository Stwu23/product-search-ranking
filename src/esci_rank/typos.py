"""Make realistic one-letter spelling mistakes in queries.

Used in two places that must not share random seeds: training on misspelled
queries, and measuring how much a ranker loses when a query is misspelled.
"""

import re

import numpy as np

# Letters next to each other on a QWERTY keyboard.
_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
NEIGHBOURS = {c: set() for row in _ROWS for c in row}
for _r, _row in enumerate(_ROWS):
    for _i, _c in enumerate(_row):
        for _other in (_row[_i - 1 : _i] + _row[_i + 1 : _i + 2] + (_ROWS[_r + 1][max(_i - 1, 0) : _i + 1] if _r < 2 else "")):
            NEIGHBOURS[_c].add(_other)
            NEIGHBOURS[_other].add(_c)
NEIGHBOURS = {c: "".join(sorted(n)) for c, n in NEIGHBOURS.items()}

WORD = re.compile(r"(?<![a-z0-9])[a-z]{4,}(?![a-z0-9])", re.IGNORECASE)


def misspell_word(word: str, rng: np.random.Generator) -> str:
    """Drop, double, swap or replace one letter. The first letter stays, as in most real typos."""
    while True:
        i = int(rng.integers(1, len(word)))
        kind = rng.integers(4)
        if kind == 0:
            out = word[:i] + word[i + 1 :]
        elif kind == 1:
            out = word[:i] + word[i] + word[i:]
        elif kind == 2 and i + 1 < len(word):
            out = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        elif kind == 3:
            out = word[:i] + str(rng.choice(list(NEIGHBOURS[word[i].lower()]))) + word[i + 1 :]
        else:
            continue
        if out != word:  # swapping two equal letters changes nothing
            return out


def misspell(query: str, rng: np.random.Generator) -> str:
    """One mistake in one word of four or more letters. Other queries come back unchanged.

    Words with digits are left alone: changing "a1502" asks for another product.
    """
    words = list(WORD.finditer(query))
    if not words:
        return query
    word = words[int(rng.integers(len(words)))]
    return query[: word.start()] + misspell_word(word.group(), rng) + query[word.end() :]


def misspell_queries(query_ids, queries, seed: int) -> list[str]:
    """Misspell each query once. All rows of a query get the same mistake.

    The mistake depends only on the seed and the query id, so every ranker is
    tested on the same misspelled queries, whatever the row order.
    """
    done = {}
    for qid, query in zip(query_ids, queries):
        if qid not in done:
            done[qid] = misspell(query, np.random.default_rng([seed, int(qid)]))
    return [done[qid] for qid in query_ids]
