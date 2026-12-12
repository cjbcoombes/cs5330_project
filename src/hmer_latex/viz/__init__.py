"""Local Flask visualization tool for HMER inference (M2: walking skeleton).

Pick a sample image and a checkpoint, run inference, and see the predicted
LaTeX, the ground-truth LaTeX, and a token-level diff between them. No
attention overlay, no LaTeX typesetting, no freehand canvas yet -- those are
later milestones (M4/M5+).

Run with `python -m hmer_latex.viz`.
"""
