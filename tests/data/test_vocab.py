"""Tokenizer tests.

These pin down behavior verified against the real CROHME 2023 corpus. If a
change to _TOKEN_RE breaks one of these, the vocab silently changes shape
and every existing checkpoint becomes undecodable -- hence the tests.
"""

import json
from pathlib import Path

import pytest

from hmer_latex.data.vocab import (
    EOS,
    PAD,
    SOS,
    SOS_R2L,
    UNK,
    Vocab,
    is_corrupt_label,
    tokenize_latex,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        # Plain, unspaced -- the CROHME 2023 style.
        ("(d+1)\\times(d+n+1)", "( d + 1 ) \\times ( d + n + 1 )"),
        # $-wrapped -- the CROHME 2012/2019 style.
        ("$x^{2}+1$", "x ^ { 2 } + 1"),
        # Already space-separated: tokenizing is a no-op.
        ("x ^ { 2 } + 1", "x ^ { 2 } + 1"),
        # Multi-char control words must not be split into backslash + letters.
        ("\\sum_{i\\leq d}", "\\sum _ { i \\leq d }"),
        # Multi-digit numbers are one token per digit, as CROHME scores them.
        ("120", "1 2 0"),
        # Control symbols: a backslash followed by a non-letter.
        ("\\{a\\}", "\\{ a \\}"),
    ],
)
def test_tokenize_latex(raw, expected):
    assert tokenize_latex(raw) == expected


def test_internal_spaces_are_not_stripped_before_tokenizing():
    """tokenize_latex must NOT collapse internal whitespace before applying
    the regex. "\\ " (backslash-space) really occurs in CROHME labels, and
    stripping spaces first fuses command names with the following letter:
    this label would become ['\\pid', '\\=', '2', '\\pir'].

    The "\\ " itself is then dropped as zero-ink, but it has to be *matched*
    as one token first for the rest of the label to come out right.
    """
    assert tokenize_latex("\\pi d\\ = 2\\pi r").split() == [
        "\\pi", "d", "=", "2", "\\pi", "r",
    ]


@pytest.mark.parametrize("spacing", ["\\ ", "\\!", "\\;", "\\quad"])
def test_zero_ink_spacing_commands_are_dropped(spacing):
    """Spacing commands put no ink on the page, so there is nothing in a
    handwritten image to predict them from.

    Written with a trailing space, as LaTeX itself requires: "a\\quadb" is
    the single command \\quadb, not \\quad followed by b, and the tokenizer
    reads it the same way.
    """
    assert tokenize_latex(f"a{spacing} b") == "a b"


def test_no_token_contains_whitespace():
    """The space-joined labels.tsv format can only round-trip tokens that
    contain no whitespace -- Vocab.encode splits on it."""
    tokens = tokenize_latex("\\pi d\\ = 2\\pi r\\!+\\;1").split()
    assert tokens == tokenize_latex(" ".join(tokens)).split()


def test_stray_mid_string_dollar_is_dropped():
    """A handful of real labels carry a '$' in the middle, not just at the ends."""
    assert "$" not in tokenize_latex("\\left| $\\frac{a}{b} \\right|")


def test_tokenize_is_idempotent():
    once = tokenize_latex("$f=Ce^{\\frac{1}{\\theta}}$")
    assert tokenize_latex(once) == once


# -- Stage 1.5: CROHME <-> HME100K label canonicalization --
#
# Rules A (delete), B (unwrap), C (rewrite) applied inside tokenize_latex;
# rule D (corrupt-expression drop) is the separate `is_corrupt_label`
# predicate -- see the plan doc's Stage 1.5 section for the full tables.


@pytest.mark.parametrize("deleted", ["\\left", "\\right", "\\Big", "\\Bigg"])
def test_zero_ink_layout_commands_are_deleted(deleted):
    """A. \\left/\\right/\\Big/\\Bigg carry no ink of their own; the
    delimiter/content token that follows survives untouched."""
    assert tokenize_latex(f"{deleted} ( x ) {deleted}") == "( x )"


def test_left_right_paren_example():
    assert tokenize_latex("\\left ( x \\right )") == "( x )"


def test_left_right_vert_rewrites_to_vert():
    """\\left |/\\right | combines rule A (delete \\left/\\right) with rule C
    (| -> \\vert)."""
    assert tokenize_latex("\\left | x \\right |") == "\\vert x \\vert"


@pytest.mark.parametrize("cmd", ["\\mbox", "\\mathrm"])
def test_unwrap_single_token(cmd):
    """B. CMD { ... } -> ... for a single-token wrapped content (92% of the
    real occurrences)."""
    assert tokenize_latex(f"a + {cmd}{{x}} + b") == "a + x + b"


@pytest.mark.parametrize("cmd", ["\\mbox", "\\mathrm"])
def test_unwrap_multi_token(cmd):
    assert tokenize_latex(f"{cmd}{{ab c}}") == "a b c"


def test_unwrap_handles_nesting():
    """Brace matching must track depth, not just the first closing brace."""
    assert tokenize_latex("\\mbox{a{b}c}") == "a { b } c"


@pytest.mark.parametrize("cmd", ["\\mbox", "\\mathrm"])
def test_bare_unwrap_command_without_brace_just_drops_the_token(cmd):
    """The 22 occurrences not followed by '{' drop only the bare command."""
    assert tokenize_latex(f"a {cmd} b") == "a b"


@pytest.mark.parametrize(
    "raw,expected_token",
    [
        ("\\lt", "<"),
        ("\\gt", ">"),
        ("|", "\\vert"),
        ("'", "\\prime"),
        ("\\to", "\\rightarrow"),
        ("\\ldots", "\\cdots"),
        ("\\dots", "\\cdots"),
        ("\\lbrack", "["),
        ("\\rbrack", "]"),
        ("\\geqslant", "\\geq"),
        ("\\mid", "\\vert"),
    ],
)
def test_rewrite_pairs(raw, expected_token):
    """C. Each of the 11 variant spellings normalizes to its one canonical
    form, bidirectionally (CROHME-only and HME100K-only sources alike)."""
    assert tokenize_latex(f"a {raw} b") == f"a {expected_token} b"


def test_parallel_is_not_merged_into_vert():
    """\\parallel (‖) is a distinct glyph from |/\\vert and must survive
    untouched -- it is deliberately excluded from the rewrite table."""
    assert tokenize_latex("a \\parallel b") == "a \\parallel b"


@pytest.mark.parametrize(
    "corrupt_token", ["\\gtM", "\\gtp", "\\ltN", "\\ltl", "\\ltq", "\\vtop", "\\hbox"]
)
def test_is_corrupt_label_detects_each_marker(corrupt_token):
    assert is_corrupt_label(tokenize_latex(f"a {corrupt_token} b"))


def test_is_corrupt_label_detects_bare_trailing_backslash():
    """A lone backslash with nothing recognizable after it (not "\\ ",
    which is the zero-ink spacing command and is dropped, not flagged)."""
    assert is_corrupt_label(tokenize_latex("a \\"))


def test_is_corrupt_label_false_on_clean_label():
    assert not is_corrupt_label(tokenize_latex("x ^ { 2 } + 1"))


@pytest.mark.parametrize(
    "raw",
    [
        "\\left ( x \\right )",
        "\\mbox{abc}",
        "a \\lt b \\gt c",
        "\\left | $\\frac{a}{b} \\right |",
    ],
)
def test_stage_1_5_normalization_is_idempotent(raw):
    """Normalization must not need a second pass -- no rewrite *target* is
    also a rewrite *source*, and deleted/unwrapped command tokens no longer
    appear in the output."""
    once = tokenize_latex(raw)
    assert tokenize_latex(once) == once


def test_vocab_roundtrips_tokenized_labels():
    """tokenize_latex output feeds Vocab directly -- check the seam holds."""
    labels = [tokenize_latex(s) for s in ("$x^{2}$", "a+b", "\\frac{1}{2}")]
    vocab = Vocab.build_from_labels(labels)
    for label in labels:
        assert vocab.decode(vocab.encode(label)) == label


def test_sos_r2l_is_a_fixed_fifth_special_token():
    """PAD=0, SOS=1, EOS=2, UNK=3 are hardcoded elsewhere (tests/models); the
    BTTR right-to-left start token has to be appended after them, not
    inserted, or every id downstream of it shifts."""
    vocab = Vocab(["a", "b"])
    assert [vocab.stoi[t] for t in (PAD, SOS, EOS, UNK, SOS_R2L)] == [0, 1, 2, 3, 4]


def test_load_trusts_a_file_with_specials_verbatim(tmp_path: Path):
    """A file whose list already contains specials (the normal case -- every
    file this codebase writes via Vocab.save round-trips this way) must load
    exactly as stored, with no re-prepending. In particular, a 138-entry
    pre-SOS_R2L file (four specials, no `<sos_r2l>`) must stay 138 tokens,
    not grow to 139 by having `<sos_r2l>` reinserted."""
    real_tokens = [f"tok{i}" for i in range(134)]
    old_itos = [PAD, SOS, EOS, UNK, *real_tokens]
    path = tmp_path / "vocab_pre_bttr.json"
    path.write_text(json.dumps(old_itos))

    vocab = Vocab.load(path)

    assert len(vocab) == len(old_itos) == 138
    assert vocab.itos == old_itos
    assert vocab.itos[4] == real_tokens[0]
    assert SOS_R2L not in vocab.stoi


def test_load_prepends_specials_when_file_has_none(tmp_path: Path):
    """A file with no specials at all (the genuinely pre-specials case -- a
    bare sorted symbol list, e.g. straight from build_from_labels before
    specials existed) still gets today's specials prepended."""
    bare_tokens = ["a", "b"]
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(bare_tokens))

    vocab = Vocab.load(path)

    assert SOS_R2L in vocab.stoi
    assert vocab.itos[:5] == [PAD, SOS, EOS, UNK, SOS_R2L]
    assert vocab.itos[5:] == bare_tokens
