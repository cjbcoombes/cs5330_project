# Start here

Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

## Install

```bash
uv sync
```

## Run `inspect_generate.ipynb`

Run the notebook at `notebooks/inspect_generate.ipynb`, using python provided by the uv `.venv`.

Run all cells top to bottom.

## Run the viz tool

```bash
uv run python -m hmer_latex.viz
```

Then open http://127.0.0.1:5050.

You can:
 - Select a checkpoint (some allow bidirectional inference, some don't)
 - Select a dataset (CROHME generated or HME100K photos)
 - Select augmentation to apply to the sample (CROHME only)
 - Run inference
 - View inference vs ground truth
 - View beam search, bidirectional fusion, cross attention, and self-attention visualizations
