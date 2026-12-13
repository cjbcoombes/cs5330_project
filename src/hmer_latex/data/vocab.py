"""LaTeX token vocabulary: string <-> integer id mapping for the decoder.

Tokens are whitespace-separated LaTeX symbols (CROHME-style ground truth,
e.g. "x ^ { 2 } + y ^ { 2 } = 1"), plus special tokens for padding, start,
end, and unknown.

`tokenize_latex` produces that whitespace-separated form from raw CROHME
annotations. It runs at render time (see render_inkml.render_dataset), so
labels.tsv is already canonical and `Vocab` only ever has to `.split()`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PAD, SOS, EOS, UNK, SOS_R2L = "<pad>", "<sos>", "<eos>", "<unk>", "<sos_r2l>"
SPECIAL_TOKENS = [PAD, SOS, EOS, UNK, SOS_R2L]

# Order matters: multi-character control sequences must be tried before the
# single-character fallback, or "\\frac" tokenizes as "\\" + "f" + "r" + ...
#   \\[a-zA-Z]+  control words: \\frac, \\leq, \\theta
#   \\.          control symbols: \\{, \\}, \\!, and "\\ " (backslash-space)
#   [{}^_]       structural LaTeX
#   [0-9]|[a-zA-Z]  one symbol per character ("12" is two tokens, as CROHME scores it)
#   [^\s]        anything else: + - ( ) = | . , etc.
_TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\.|[{}^_]|[0-9]|[a-zA-Z]|[^\s]")

# LaTeX spacing commands. These render as whitespace -- they put no ink on the
# page, so there is nothing in a handwritten image for the model to condition
# on, and predicting them is pure guesswork. 68 occurrences across 56 of the
# 12024 real-ink train labels (0.47%), so dropping them costs almost nothing
# and removes three unpredictable tokens from the vocabulary.
#
# Dropping "\ " specifically is also what keeps the space-joined labels.tsv
# format lossless: a token that *contains* a space cannot survive
# " ".join(...) followed by .split().
_ZERO_INK_TOKENS = frozenset(
    {"\\ ", "\\!", "\\,", "\\;", "\\:", "\\>", "\\quad", "\\qquad", "\\thinspace"}
)

# -- CROHME <-> HME100K label canonicalization (Stage 1.5, see the plan doc) --
#
# The two corpora annotate *identical ink* with different tokens: 21.9% of
# CROHME train expressions contain a token HME100K never uses (0% the other
# way). Left alone, a CROHME-pretrained model learns to emit tokens the
# finetune target never shows it, and finetuning spends capacity unlearning
# them. Normalizing here -- not in the loader -- bakes the fix into
# labels.tsv on disk, which is the single artifact the vocab, the loader, the
# viz ground-truth display, and `eval` references all read.
#
# This is bidirectional canonicalization, not a CROHME-only patch: HME100K
# has its own variant spellings too (`\geqslant` 33 vs `\geq` 531; `\mid` 6
# vs `\vert` 3140 occurrences).

# A. Delete -- zero-ink layout commands; the delimiter/content token that
# follows survives. Verified safe: `\left`/`\right` are always followed by a
# real delimiter in the corpus (`(` 766, `[` 150, `|` 25, `\{` 1 times) --
# there is no bare `\left.`. Counts: \left 942, \right 942, \Big 34, \Bigg 168.
#
# Deliberately accepted loss: deleting \Big/\Bigg discards delimiter-size
# information for 84 expressions.
_DELETE_TOKENS = frozenset({"\\left", "\\right", "\\Big", "\\Bigg"})

# B. Unwrap CMD { ... } -> ... . 1,890 of 1,912 occurrences (\mbox 1847,
# \mathrm 65) are brace-balanced, 92% wrapping a single token; the 22 not
# followed by "{" just drop the bare command token.
_UNWRAP_COMMANDS = frozenset({"\\mbox", "\\mathrm"})

# C. Rewrite to one canonical spelling. Not merged: `\parallel` (‖, 2
# occurrences) is a distinct glyph from `|`/`\vert` and is left alone.
#
# Deliberately accepted loss: \ldots -> \cdots merges baseline and centered
# dots, which CROHME genuinely distinguishes (181 vs 154 occurrences);
# HME100K only ever writes \cdots.
_REWRITE_TOKENS = {
    "\\lt": "<",  # CROHME 126, HME100K 0
    "\\gt": ">",  # CROHME 67, HME100K 0
    "|": "\\vert",  # CROHME 658, HME100K 0
    "'": "\\prime",  # CROHME 20, HME100K 0
    "\\to": "\\rightarrow",  # CROHME 154, HME100K 0
    "\\ldots": "\\cdots",  # CROHME 181, HME100K 0
    "\\dots": "\\cdots",  # CROHME 1, HME100K 0
    "\\lbrack": "[",  # CROHME 8, HME100K 0
    "\\rbrack": "]",  # CROHME 8, HME100K 0
    "\\geqslant": "\\geq",  # CROHME 0, HME100K 33
    "\\mid": "\\vert",  # CROHME 0, HME100K 6
}

# D. Corrupt-expression markers -- mangled ground truth (e.g. "u _ n \gtM";
# "\frac { a \vtop { \hbox { \sqrt { } } \hbox { 3 } } } { 4 }"). 7 CROHME
# expressions contain one of these. This can't live inside `tokenize_latex`
# (which returns a string, not a drop/keep decision) -- see
# `is_corrupt_label` below, called from both prep paths.
CORRUPT_TOKENS = frozenset({"\\gtM", "\\gtp", "\\ltN", "\\ltl", "\\ltq", "\\vtop", "\\hbox", "\\"})


def is_corrupt_label(tokenized: str) -> bool:
    """True if a (already-tokenized) label contains a corrupt-annotation
    marker token and should be dropped from the dataset entirely -- see
    CORRUPT_TOKENS. Call this from every prep path (render_inkml.render_dataset,
    scripts/prepare_hme100k.py), after tokenize_latex, before writing the row."""
    return not CORRUPT_TOKENS.isdisjoint(tokenized.split())


def tokenize_latex(raw: str) -> str:
    """CROHME ground-truth string -> canonical space-joined token string.

    CROHME truth annotations are not consistently formatted: some are wrapped
    in "$...$", some are already space-separated, most are not. This maps all
    of them onto one canonical form that `Vocab` can split on whitespace, and
    additionally normalizes CROHME and HME100K's divergent spellings for the
    same ink onto one canonical token (see the module-level comment above
    _DELETE_TOKENS for why this lives here and not in the loader).

    Order: tokenize -> drop zero-ink spacing tokens -> delete zero-ink layout
    tokens (A) -> unwrap \\mbox/\\mathrm (B) -> rewrite variant spellings to
    their canonical form (C) -> join. Corrupt-expression dropping (D) is a
    separate predicate, `is_corrupt_label`, because this function returns a
    string and can't signal "discard this sample."

    Three things here are load-bearing and verified against the corpus:

    - The regex runs on the string with its *internal spaces intact*. The
      "\\." alternative is what captures "\\ " (backslash-space), which
      really does occur in the data. Collapsing spaces first would turn
      "\\pi d\\ = 2\\pi r" into ["\\pid", "\\=", "2", "\\pir"] -- command
      names fused with the following letter.
    - Zero-ink spacing commands are then dropped (see _ZERO_INK_TOKENS).
    - Every "$" is dropped, not just leading/trailing ones, because a handful
      of labels carry a stray "$" mid-string.

    Idempotent: tokenizing already-tokenized output is a no-op. This holds
    for the CROHME/HME100K normalization too -- no rewrite *target* is also
    a rewrite *source*, _DELETE_TOKENS/_UNWRAP_COMMANDS no longer appear in
    the output, and a second pass over normalized output is therefore a
    no-op. Tested explicitly in tests/data/test_vocab.py.
    """
    tokens = _TOKEN_RE.findall(raw.replace("$", "").strip())
    tokens = [t for t in tokens if t not in _ZERO_INK_TOKENS]
    tokens = [t for t in tokens if t not in _DELETE_TOKENS]
    tokens = _unwrap_commands(tokens)
    tokens = [_REWRITE_TOKENS.get(t, t) for t in tokens]
    return " ".join(tokens)


def _unwrap_commands(tokens: list[str]) -> list[str]:
    """Replace `CMD { ... }` with `...` for every CMD in _UNWRAP_COMMANDS,
    brace-matched so nested/multi-token contents survive intact. A CMD not
    immediately followed by "{" just has the command token dropped (the 22
    bare-command cases)."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in _UNWRAP_COMMANDS and i + 1 < n and tokens[i + 1] == "{":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if tokens[j] == "{":
                    depth += 1
                elif tokens[j] == "}":
                    depth -= 1
                j += 1
            # tokens[i+2 : j-1] is the content between the matched braces.
            out.extend(tokens[i + 2 : j - 1])
            i = j
        elif tok in _UNWRAP_COMMANDS:
            i += 1  # bare command, no following "{": just drop it
        else:
            out.append(tok)
            i += 1
    return out


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = SPECIAL_TOKENS + [t for t in tokens if t not in SPECIAL_TOKENS]
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, latex: str) -> list[int]:
        unk_id = self.stoi[UNK]
        return [self.stoi.get(tok, unk_id) for tok in latex.strip().split()]

    def decode(self, ids: list[int]) -> str:
        tokens = [self.itos[i] for i in ids if self.itos[i] not in (PAD, SOS, EOS)]
        return " ".join(tokens)

    @classmethod
    def build_from_labels(cls, labels: list[str]) -> "Vocab":
        seen: set[str] = set()
        for label in labels:
            seen.update(label.strip().split())
        return cls(sorted(seen))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos, indent=2))

    @classmethod
    def _from_itos(cls, itos: list[str]) -> "Vocab":
        """Build a Vocab from an itos list taken verbatim -- no
        `SPECIAL_TOKENS` prepending. Unlike `cls(...)`, this does not route
        through `__init__`, which unconditionally re-prepends the *current*
        `SPECIAL_TOKENS` and would silently corrupt an already-correct,
        on-disk ordering (e.g. a checkpoint-era vocab saved before
        `SOS_R2L` existed)."""
        vocab = cls.__new__(cls)
        vocab.itos = itos
        vocab.stoi = {tok: i for i, tok in enumerate(itos)}
        return vocab

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        """Load a vocab from a JSON list of tokens written by `Vocab.save`
        (or by any other code producing that same format).

        Contract: if the file's list already contains at least one member of
        `SPECIAL_TOKENS`, it is trusted *verbatim* as `itos` -- this is the
        normal case, since `Vocab.save` always writes `self.itos`, which
        always includes the specials, so any file this codebase writes
        round-trips exactly. Otherwise (no specials present at all -- a
        genuinely pre-specials file, e.g. a bare sorted symbol list) today's
        specials are prepended, matching the historical behavior.

        This must NOT silently re-prepend `SPECIAL_TOKENS` onto a file that
        already has its own (possibly older, shorter) special-token prefix --
        doing so previously turned a 138-token on-disk vocab back into a
        139-token one by reinserting `<sos_r2l>`, which is exactly the bug
        this contract fixes.
        """
        itos = json.loads(Path(path).read_text())
        if any(tok in SPECIAL_TOKENS for tok in itos):
            return cls._from_itos(itos)
        return cls(itos)
