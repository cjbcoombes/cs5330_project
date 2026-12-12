"""Expression-level recognition metrics: ExpRate and friends.

ExpRate is the standard CROHME headline number: the fraction of expressions
predicted *exactly* right. Nothing partial counts -- one wrong token in a
50-token formula scores the same as predicting nothing.

Two things worth being precise about:

- `exprate_leq1` / `exprate_leq2` are **error-tolerance bands**: the fraction
  of expressions within an edit distance of 1 / 2 tokens of the reference.
  They are not top-k beam candidates (a different axis entirely), and by
  construction exprate <= exprate_leq1 <= exprate_leq2.
- All of this is computed over *token sequences*, which is the approximation
  the literature reports. CROHME's official tool scores label *graphs*, so a
  prediction that is structurally equivalent but written differently (e.g.
  different brace placement) counts as wrong here and right there.
"""

from __future__ import annotations

from collections.abc import Sequence

import editdistance


def align_tokens(pred: list[str], ref: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment between `pred` and `ref`, with backtrace.

    Unweighted Levenshtein (substitution/insertion/deletion all cost 1), the
    same cost model `editdistance.eval` uses -- that's what makes the
    sub/ins/del op count here exactly match `editdistance.eval(pred, ref)`
    (see tests/test_metrics.py for a direct check of that invariant).

    Returns a list of `(op, pred_idx, ref_idx)` triples, in order:

    - `"equal"`: pred[pred_idx] == ref[ref_idx].
    - `"sub"`: pred[pred_idx] replaces ref[ref_idx].
    - `"ins"`: pred[pred_idx] has no counterpart in ref (ref_idx is None).
    - `"del"`: ref[ref_idx] has no counterpart in pred (pred_idx is None).

    Reading the ops in order and dropping each op's None-valued index
    reconstructs both `pred` (from the pred_idx-bearing ops) and `ref` (from
    the ref_idx-bearing ops).
    """
    n, m = len(pred), len(ref)
    # dp[i][j] = edit distance between pred[:i] and ref[:j].
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pred[i - 1] == ref[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    # Backtrace from (n, m) to (0, 0), then reverse.
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and pred[i - 1] == ref[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("equal", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("ins", i - 1, None))
            i -= 1
        else:
            ops.append(("del", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def expression_metrics(
    preds: Sequence[Sequence[str]], refs: Sequence[Sequence[str]]
) -> dict[str, float]:
    """Score predicted token sequences against references.

    Both arguments are sequences of token *lists* (not joined strings): the
    metric counts whole LaTeX tokens, so "\\frac" is one edit, not five.
    """
    if len(preds) != len(refs):
        raise ValueError(f"{len(preds)} predictions vs {len(refs)} references")
    if not preds:
        return {
            "exprate": 0.0,
            "exprate_leq1": 0.0,
            "exprate_leq2": 0.0,
            "symbol_error_rate": 0.0,
            "n": 0,
        }

    distances = [editdistance.eval(p, r) for p, r in zip(preds, refs)]
    n = len(distances)
    ref_tokens = sum(len(r) for r in refs)

    return {
        "exprate": sum(d == 0 for d in distances) / n,
        "exprate_leq1": sum(d <= 1 for d in distances) / n,
        "exprate_leq2": sum(d <= 2 for d in distances) / n,
        # Total edits over total reference tokens -- token-weighted, so it is
        # not thrown off by one badly-wrong short expression.
        "symbol_error_rate": sum(distances) / max(ref_tokens, 1),
        "n": n,
    }
