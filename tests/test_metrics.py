"""expression_metrics: the tolerance bands and the token-weighted SER."""

import random

import editdistance

from hmer_latex.metrics import align_tokens, expression_metrics


def toks(s: str) -> list[str]:
    return s.split()


def test_perfect_predictions_score_one():
    refs = [toks("x ^ { 2 }"), toks("a + b")]
    m = expression_metrics(refs, refs)

    assert m["exprate"] == 1.0
    assert m["exprate_leq1"] == 1.0
    assert m["symbol_error_rate"] == 0.0
    assert m["n"] == 2


def test_bands_are_monotonic_and_count_token_edits():
    """One substitution, one insertion, one hopeless case.

    Distances are 1, 2 and 5, so exact=0/3, <=1 = 1/3, <=2 = 2/3.
    """
    refs = [toks("a + b"), toks("a + b"), toks("a + b")]
    preds = [toks("a - b"), toks("a + b + c"), toks("x y z w v")]

    m = expression_metrics(preds, refs)

    assert m["exprate"] == 0.0
    assert m["exprate_leq1"] == 1 / 3
    assert m["exprate_leq2"] == 2 / 3
    assert m["exprate"] <= m["exprate_leq1"] <= m["exprate_leq2"]


def test_multichar_tokens_count_as_one_edit():
    """The whole point of scoring token lists rather than characters."""
    m = expression_metrics([toks("\\alpha")], [toks("\\beta")])

    assert m["symbol_error_rate"] == 1.0


def test_symbol_error_rate_is_token_weighted():
    """2 edits over 7 reference tokens, not the mean of per-expression rates."""
    refs = [toks("a"), toks("a + b = c d")]
    preds = [toks("b"), toks("a + b = c x")]

    m = expression_metrics(preds, refs)

    assert m["symbol_error_rate"] == 2 / 7


def test_empty_input_does_not_divide_by_zero():
    assert expression_metrics([], [])["n"] == 0


def _edit_op_count(ops: list[tuple[str, int | None, int | None]]) -> int:
    return sum(op != "equal" for op, _, _ in ops)


def _reconstruct(ops, pred, ref) -> tuple[list[str], list[str]]:
    """Rebuild pred/ref from the alignment, to check it's actually faithful."""
    got_pred = [pred[pi] for op, pi, _ in ops if pi is not None]
    got_ref = [ref[ri] for op, _, ri in ops if ri is not None]
    return got_pred, got_ref


def test_align_tokens_empty():
    ops = align_tokens([], [])
    assert ops == []


def test_align_tokens_identical():
    seq = toks("x ^ { 2 } + y ^ { 2 }")
    ops = align_tokens(seq, seq)
    assert all(op == "equal" for op, _, _ in ops)
    assert _edit_op_count(ops) == 0 == editdistance.eval(seq, seq)


def test_align_tokens_pure_substitution():
    pred, ref = toks("a - b"), toks("a + b")
    ops = align_tokens(pred, ref)
    assert _edit_op_count(ops) == editdistance.eval(pred, ref) == 1
    assert sum(op == "sub" for op, _, _ in ops) == 1


def test_align_tokens_pure_insertion():
    pred, ref = toks("a + b + c"), toks("a + b")
    ops = align_tokens(pred, ref)
    assert _edit_op_count(ops) == editdistance.eval(pred, ref)
    assert all(op in ("equal", "ins") for op, _, _ in ops)
    assert sum(op == "ins" for op, _, _ in ops) >= 1


def test_align_tokens_pure_deletion():
    pred, ref = toks("a + b"), toks("a + b + c")
    ops = align_tokens(pred, ref)
    assert _edit_op_count(ops) == editdistance.eval(pred, ref)
    assert all(op in ("equal", "del") for op, _, _ in ops)
    assert sum(op == "del" for op, _, _ in ops) >= 1


def test_align_tokens_mixed():
    pred, ref = toks("x y z w v"), toks("a + b")
    ops = align_tokens(pred, ref)
    assert _edit_op_count(ops) == editdistance.eval(pred, ref)


def test_align_tokens_reconstructs_both_sequences():
    pred, ref = toks("x ^ { 2 } + y ^ { 2 } = 1"), toks("x ^ { 2 } - y ^ { 2 } = 1")
    ops = align_tokens(pred, ref)
    got_pred, got_ref = _reconstruct(ops, pred, ref)
    assert got_pred == pred
    assert got_ref == ref


def test_align_tokens_matches_editdistance_on_random_sequences():
    """The whole point: op count must exactly equal editdistance.eval.

    Run over many random token sequences of varying length/vocab, not just
    the hand-built cases above, so the DP and backtrace are checked against
    editdistance's own distance computation rather than against each other.
    """
    rng = random.Random(0)
    vocab = ["a", "b", "c", "\\frac", "\\alpha", "+", "-", "=", "^", "_"]
    for _ in range(200):
        pred_len = rng.randint(0, 10)
        ref_len = rng.randint(0, 10)
        pred = [rng.choice(vocab) for _ in range(pred_len)]
        ref = [rng.choice(vocab) for _ in range(ref_len)]

        ops = align_tokens(pred, ref)
        assert _edit_op_count(ops) == editdistance.eval(pred, ref)

        got_pred, got_ref = _reconstruct(ops, pred, ref)
        assert got_pred == pred
        assert got_ref == ref
