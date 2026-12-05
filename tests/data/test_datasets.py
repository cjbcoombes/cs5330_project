"""collate_batch tests -- the sos/eos contract and padding live here."""

import torch

from hmer_latex.data.datasets import collate_batch, default_transform, train_transform
from hmer_latex.data.vocab import Vocab, tokenize_latex

PAD, SOS, EOS, UNK, SOS_R2L = 0, 1, 2, 3, 4


def make_batch(lengths, h=128, w=384):
    return [(torch.zeros(1, h, w), list(range(4, 4 + n))) for n in lengths]


def test_collate_shapes_and_dtypes():
    images, img_mask, tgt_in, tgt_out, mask = collate_batch(make_batch([3, 7, 5]), PAD, SOS, EOS)
    assert images.shape == (3, 1, 128, 384)
    assert img_mask.shape == (3, 128, 384)
    assert not img_mask.any()  # equal-sized images need no padding
    assert images.dtype == torch.float32
    # T = longest label + 1, to make room for sos/eos
    assert tgt_in.shape == tgt_out.shape == mask.shape == (3, 8)
    assert tgt_in.dtype == tgt_out.dtype == torch.int64
    assert mask.dtype == torch.bool


def test_teacher_forcing_offset():
    """tgt_in and tgt_out are the same ids shifted by one -- that *is* the
    teacher-forcing signal. Position t of tgt_in predicts position t of tgt_out."""
    ids = [4, 5, 6]
    _, _, tgt_in, tgt_out, _ = collate_batch([(torch.zeros(1, 4, 4), ids)], PAD, SOS, EOS)
    assert tgt_in[0].tolist() == [SOS, 4, 5, 6]
    assert tgt_out[0].tolist() == [4, 5, 6, EOS]


def test_shorter_sequences_are_pad_filled():
    _, _, tgt_in, tgt_out, _ = collate_batch(make_batch([2, 5]), PAD, SOS, EOS)
    assert tgt_in[0].tolist() == [SOS, 4, 5, PAD, PAD, PAD]
    assert tgt_out[0].tolist() == [4, 5, EOS, PAD, PAD, PAD]


def test_mask_marks_padding_of_tgt_in():
    _, _, tgt_in, _, mask = collate_batch(make_batch([2, 5]), PAD, SOS, EOS)
    assert torch.equal(mask, tgt_in == PAD)
    assert mask[0].tolist() == [False, False, False, True, True, True]
    assert not mask[1].any()


def test_default_transform_inverts_polarity():
    """The renderer writes black ink on white; the tensor must be the opposite,
    so that the encoder's zero-padding matches background rather than ink."""
    from PIL import Image

    white = default_transform()(Image.new("L", (8, 8), 255))
    black = default_transform()(Image.new("L", (8, 8), 0))
    assert white.shape == (1, 8, 8)
    assert white.max().item() == 0.0  # background -> 0
    assert black.min().item() == 1.0  # ink -> 1


def test_collate_consumes_real_vocab_output():
    """End-to-end on the actual seam: tokenize -> Vocab.encode -> collate."""
    vocab = Vocab.build_from_labels([tokenize_latex("$x^{2}+1$")])
    ids = vocab.encode(tokenize_latex("x^{2}"))
    _, _, tgt_in, tgt_out, _ = collate_batch([(torch.zeros(1, 4, 4), ids)], PAD, SOS, EOS)
    assert tgt_in[0, 0].item() == SOS
    assert tgt_out[0, len(ids)].item() == EOS
    assert vocab.decode(tgt_out[0].tolist()) == "x ^ { 2 }"


def test_collate_pads_mixed_image_sizes_to_a_multiple():
    """"tight" render mode gives every expression its own size, so collate
    pads right/bottom to the batch max, rounded up to `size_multiple`."""
    batch = [(torch.ones(1, 40, 100), [5]), (torch.ones(1, 64, 300), [6])]

    images, img_mask, *_ = collate_batch(batch, PAD, SOS, EOS, size_multiple=32)

    # max 64x300 -> rounded up to 64x320
    assert images.shape == (2, 1, 64, 320)
    assert img_mask.shape == (2, 64, 320)


def test_collate_image_mask_marks_exactly_the_padding():
    batch = [(torch.ones(1, 40, 100), [5]), (torch.ones(1, 64, 300), [6])]

    images, img_mask, *_ = collate_batch(batch, PAD, SOS, EOS, size_multiple=32)

    # sample 0 is real in its own 40x100 corner and padding everywhere else
    assert not img_mask[0, :40, :100].any()
    assert img_mask[0, 40:, :].all()
    assert img_mask[0, :, 100:].all()
    # and the padded pixels are 0, i.e. background after the polarity flip,
    # which is also what the encoder's convs pad with
    assert (images[0, 0, 40:, :] == 0).all()
    assert (images[0, 0, :, 100:] == 0).all()


def test_collate_rounds_up_to_the_encoder_stride():
    """HMERModel.encode downsamples the mask by the encoder's total stride;
    padding to a multiple of it is what keeps that arithmetic exact."""
    batch = [(torch.ones(1, 33, 65), [5])]

    images, _, *_ = collate_batch(batch, PAD, SOS, EOS, size_multiple=32)

    assert images.shape == (1, 1, 64, 96)


def test_collate_without_sos_r2l_id_returns_the_plain_5_tuple():
    """sos_r2l_id=None (the default) must not change existing callers'
    return shape -- eval.py and non-bidirectional loaders rely on this."""
    out = collate_batch(make_batch([3, 5]), PAD, SOS, EOS)
    assert len(out) == 5


def test_collate_with_sos_r2l_id_returns_the_bidirectional_8_tuple():
    out = collate_batch(make_batch([3, 5]), PAD, SOS, EOS, sos_r2l_id=SOS_R2L)
    assert len(out) == 8
    (
        images, img_mask, tgt_in, tgt_out, tgt_mask,
        tgt_in_r2l, tgt_out_r2l, tgt_mask_r2l,
    ) = out
    assert tgt_in_r2l.shape == tgt_in.shape
    assert tgt_out_r2l.shape == tgt_out.shape
    assert tgt_mask_r2l.dtype == torch.bool


def test_r2l_targets_are_the_reversed_ids_with_their_own_sos():
    ids = [4, 5, 6]
    *_, tgt_in_r2l, tgt_out_r2l, _ = collate_batch(
        [(torch.zeros(1, 4, 4), ids)], PAD, SOS, EOS, sos_r2l_id=SOS_R2L
    )
    assert tgt_in_r2l[0].tolist() == [SOS_R2L, 6, 5, 4]
    assert tgt_out_r2l[0].tolist() == [6, 5, 4, EOS]


def test_r2l_targets_pad_fill_matches_the_l2r_convention():
    """Shorter-than-max sequences pad the same way on both directions."""
    _, _, tgt_in, tgt_out, _, tgt_in_r2l, tgt_out_r2l, tgt_mask_r2l = collate_batch(
        make_batch([2, 5]), PAD, SOS, EOS, sos_r2l_id=SOS_R2L
    )
    assert tgt_in_r2l[0].tolist() == [SOS_R2L, 5, 4, PAD, PAD, PAD]
    assert tgt_out_r2l[0].tolist() == [5, 4, EOS, PAD, PAD, PAD]
    assert torch.equal(tgt_mask_r2l, tgt_in_r2l == PAD)
    # L2R targets are untouched by requesting the R2L ones too.
    assert tgt_in[0].tolist() == [SOS, 4, 5, PAD, PAD, PAD]
    assert tgt_out[0].tolist() == [4, 5, EOS, PAD, PAD, PAD]


def test_labels_file_override_reads_the_right_file(tmp_path):
    """HMEDataset(labels_file=...) lets one split dir serve several label
    subsets over the same images (e.g. hme100k_test's easy/medium/hard)."""
    from PIL import Image

    from hmer_latex.data.datasets import HMEDataset

    Image.new("L", (8, 8), 255).save(tmp_path / "a.png")
    with open(tmp_path / "labels.tsv", "w", newline="") as f:
        f.write("a.png\tx + 1\n")
    with open(tmp_path / "labels_easy.tsv", "w", newline="") as f:
        f.write("a.png\ty\n")

    vocab = Vocab.build_from_labels(["x + 1", "y"])

    default = HMEDataset(tmp_path, vocab)
    assert default.samples == [("a.png", "x + 1")]

    easy = HMEDataset(tmp_path, vocab, labels_file="labels_easy.tsv")
    assert easy.samples == [("a.png", "y")]


def test_stroke_variation_dataset_contract(tmp_path):
    """Same __getitem__ contract as HMEDataset, .samples shape, and
    set_epoch actually changes the draw."""
    import numpy as np

    from hmer_latex.data.datasets import StrokeVariationDataset
    from hmer_latex.data.stroke_cache import save_stroke_cache
    from hmer_latex.data.variations import LEVELS

    inkml = """<ink xmlns="http://www.w3.org/2003/InkML">
<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/></traceFormat>
<annotation type="truth">$x^{2}$</annotation>
<trace id="0">10 10, 20 20, 30 10</trace>
<trace id="1">40 5, 45 8</trace>
</ink>
"""
    (tmp_path / "sample.inkml").write_text(inkml)
    cache_path = tmp_path / "cache.npz"
    save_stroke_cache([tmp_path], cache_path, show_progress=False)

    from hmer_latex.data.stroke_cache import StrokeCache

    cache = StrokeCache(cache_path)
    vocab = Vocab.build_from_labels(["x ^ { 2 }"])
    dataset = StrokeVariationDataset(cache, vocab, LEVELS["large"])

    assert dataset.samples == [("sample", "x ^ { 2 }")]
    assert isinstance(dataset.samples, list)
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in dataset.samples)
    assert all(isinstance(i, str) and isinstance(l, str) for i, l in dataset.samples)

    image, token_ids = dataset[0]
    assert token_ids == vocab.encode("x ^ { 2 }")
    assert hasattr(image, "mode")  # transform=None -> still a PIL Image

    # Same epoch, same idx -> identical draw.
    image_a, _ = dataset[0]
    image_b, _ = dataset[0]
    np.testing.assert_array_equal(np.asarray(image_a), np.asarray(image_b))

    # Changing the epoch changes the draw (same idx).
    dataset.set_epoch(1)
    image_c, _ = dataset[0]
    assert np.asarray(image_c).shape != np.asarray(image_a).shape or not np.array_equal(
        np.asarray(image_c), np.asarray(image_a)
    )


def test_train_transform_keeps_shape_and_polarity():
    """Augmentation runs on the PIL image, before the inversion, so it has
    to fill with white (background) rather than black (ink)."""
    from PIL import Image

    blank = Image.new("L", (64, 32), 255)
    out = train_transform()(blank)

    assert out.shape == (1, 32, 64)
    # a blank page rotated/scaled is still blank: no ink anywhere
    assert out.max().item() == 0.0
