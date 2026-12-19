"""Unit tests for scoring helpers, prompts, and option-order handling (no GPU/torch)."""
import numpy as np
import pytest

import scoring
from common import build_user_text, perm_for
from config import LETTERS, INSTR_EN


class MockTokenizer:
    """Minimal tokenizer exposing encode/decode like the HF tokenizer used by scoring."""
    def __init__(self):
        self.enc = {"A": [10, 101], " A": [201], "B": [102], " B": [202],
                    "C": [103], " C": [203], "D": [104], " D": [204]}
        self.dec = {101: "A", 201: " A", 102: "B", 202: " B",
                    103: "C", 203: " C", 104: "D", 204: " D"}

    def encode(self, s, add_special_tokens=False):
        if s not in self.enc:
            return [999]
        return list(self.enc[s])

    def decode(self, ids):
        return "".join(self.dec.get(i, "?") for i in ids)


def test_letter_token_ids_collects_bare_and_spaced_variants():
    tok = MockTokenizer()
    ids = scoring.letter_token_ids(tok)
    assert ids == [[101, 201], [102, 202], [103, 203], [104, 204]]
    assert all(isinstance(c, list) and c == sorted(c) for c in ids)


def test_letter_token_ids_deduplicates_and_asserts_missing_letter():
    class DupTok:
        def encode(self, s, add_special_tokens=False):
            return [7] if s in ("A", " A") else [8, 9] if s.strip() == "B" else []
        def decode(self, ids):
            return {7: "A", 9: " B"}.get(ids[0], "?")

    ids = scoring.letter_token_ids(DupTok(), letters=["A", "B"])
    assert ids == [[7], [9]]

    class MissingTok(DupTok):
        def encode(self, s, add_special_tokens=False):
            return [7] if s.strip() == "A" else []
    with pytest.raises(AssertionError):
        scoring.letter_token_ids(MissingTok(), letters=["A", "B"])


def test_letters_from_logits_matches_manual_logsumexp_logsoftmax():
    logits = np.array([[2.0, 1.0, 0.0, -1.0, 0.5, 0.2, -0.3, -2.0],
                       [0.1, 0.4, 0.2, 0.3, 0.0, 0.5, -0.1, 0.2]])
    letter_ids = [[0, 4], [1, 5], [2, 6], [3, 7]]
    lp = scoring.letters_from_logits(logits, letter_ids)
    raw = np.stack([np.logaddexp.reduce(logits[:, c], axis=-1) for c in letter_ids], axis=-1)
    raw = raw - raw.max(axis=-1, keepdims=True)
    expected = raw - np.log(np.exp(raw).sum(axis=-1, keepdims=True))
    assert np.allclose(lp, expected)
    assert np.allclose(np.exp(lp).sum(1), 1.0)
    assert lp.shape == (2, 4)


def test_exact_tie_goes_to_earlier_letter_and_reverse_differs():
    logits = np.zeros((1, 8))
    letter_ids = [[0, 4], [1, 5], [2, 6], [3, 7]]
    lp = scoring.letters_from_logits(logits, letter_ids)
    assert np.allclose(lp, -np.log(4.0))
    assert int(lp.argmax(1)[0]) == 0                    # earlier letter (A)
    assert int((3 - lp[:, ::-1].argmax(1))[0]) == 3     # later tie rule (D)


def test_prompt_construction_and_option_permutation():
    options = ["alpha", "beta", "gamma", "delta"]
    assert perm_for("question#1", shuffle=False) == [0, 1, 2, 3]
    p1 = perm_for("question#1", shuffle=True, seed=13)
    p2 = perm_for("question#1", shuffle=True, seed=13)
    assert p1 == p2
    assert sorted(p1) == [0, 1, 2, 3]
    # perm is deterministic per item id, independent of language/condition
    assert perm_for("question#1", shuffle=True, seed=13) == p1
    text = build_user_text(INSTR_EN, "passage text", "question?", options, p1)
    assert text.startswith(INSTR_EN)
    assert "Passage: passage text" in text
    assert "Question: question?" in text
    for j, letter in enumerate(LETTERS):
        assert f"{letter}. {options[p1[j]]}" in text
