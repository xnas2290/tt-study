"""Pure-Python scoring helpers (no torch import, unit-testable).

The scorer maps each letter A-D to every token ID whose decoded text is that bare
letter with or without a leading space, sums their probabilities by log-sum-exp at
the first answer position, then applies a four-way log-softmax. Exact top-2 ties
are broken by choosing the earlier letter (numpy/torch argmax take the first max).
"""
import numpy as np

from config import LETTERS


def letter_token_ids(tok, letters=None):
    """Token ids whose decoded text is the bare letter, with and without a leading space.

    Scores use logsumexp over these variants. ALWAYS eyeball the printed list on day 1.
    """
    letters = letters or LETTERS
    ids = []
    for L in letters:
        cand = set()
        for s in (L, " " + L):
            e = tok.encode(s, add_special_tokens=False)
            if e and tok.decode([e[-1]]).strip() == L:
                cand.add(e[-1])
        assert cand, f"no token found for letter {L}"
        ids.append(sorted(cand))
    return ids


def letters_from_logits(logits, letter_ids):
    """Numpy reference of the scorer's letter log-probabilities.

    logits: (N, V) logits at the first answer position.
    letter_ids: list of four lists of token ids, as returned by letter_token_ids.
    Returns (N, 4) log-probabilities after logsumexp per letter and log-softmax.
    """
    logits = np.asarray(logits, dtype=np.float64)
    lg = np.stack([np.logaddexp.reduce(logits[:, c], axis=-1) for c in letter_ids], axis=-1)
    lg = lg - lg.max(axis=-1, keepdims=True)
    return lg - np.log(np.exp(lg).sum(axis=-1, keepdims=True))
