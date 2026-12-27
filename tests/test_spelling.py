import numpy as np

from esci_rank.spelling import Speller, one_edit_apart
from esci_rank.typos import misspell

TITLES = (["Laptop stand, adjustable"] * 60 + ["Acon trampoline 12 ft"] * 6 + ["Trampoline cover"] * 30 + ["Icon poster"] * 80
          + ["Callaway golf driver"] * 40 + ["Hallway table lamp"] * 90 + ["Food processor 8 cup"] * 30 + ["Professor costume"] * 40
          + ["Running shoe"] * 5 + ["Running shoes for men"] * 90 + ["A1502 battery"] * 20
          + ["Plain mug"] * 20_000)  # in a tiny catalogue no word stands out enough to be a correction
speller = Speller(TITLES)


def test_one_edit_apart_agrees_with_generated_mistakes():
    rng = np.random.default_rng(0)
    for word in ["laptop", "infuser", "coffee", "book"] * 200:
        wrong = misspell(word, rng)
        assert one_edit_apart(word, wrong) and one_edit_apart(wrong, word)
    for other in ["laptop", "lapptopp", "potlap", "lap", "aplotp"]:
        assert not one_edit_apart("laptop", other)


def test_every_one_letter_mistake_finds_its_word_again():
    rng = np.random.default_rng(1)
    for word in ["laptop", "trampoline", "callaway", "processor"] * 50:
        assert word in speller.candidates(misspell(word, rng))


def test_context_decides_between_two_corrections():
    assert speller.correct("callway golf") == "callaway golf"
    assert speller.correct("callway table") == "hallway table"


def test_a_brand_is_kept_when_the_correction_does_not_fit_the_context():
    assert speller.correct("acon trampoline") == "acon trampoline"


def test_common_words_plurals_and_model_numbers_are_kept():
    for query in ["food processor", "running shoe", "a1502 battery", "xyzzyx laptop", ""]:
        assert speller.correct(query) == query


def test_only_the_wrong_word_changes():
    assert speller.correct("Labtop Stand 15.6\"") == "laptop Stand 15.6\""
