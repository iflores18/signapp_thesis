"""Depth parameters: N, L_spatial and L_temporal must stay independent.

N=3/L_temporal=1 and N=1/L_temporal=3 hold the same number of attention layers
and are different architectures. These tests pin that down structurally, so a
later refactor cannot quietly collapse one into another.
"""

import pytest
import torch
import torch.nn as nn

from models.model import STModel
from models.temporal import TransformerTemporalCell

C_IN, HIDDEN, V, HEADS, N_CLASSES = 4, 16, 6, 4, 5        # C_IN: x, y, z, trust


class DummySpatial(nn.Module):
    """Minimal stand-in with the real spatial signature. It keeps the tests of
    block wiring independent of graph arithmetic; the real GCN and GAT are run
    inside STModel further down this file."""

    def __init__(self, in_channels, out_channels, A, num_layers=1, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            nn.Linear(in_channels if i == 0 else out_channels, out_channels)
            for i in range(num_layers)
        )

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x)
        return x


def make_model(n_blocks=2, L_spatial=1, L_temporal=1):
    torch.manual_seed(0)
    model = STModel(
        spatial_cls=DummySpatial,
        temporal_cls=TransformerTemporalCell,
        n_blocks=n_blocks,
        C_in=C_IN,
        hidden=HIDDEN,
        n_classes=N_CLASSES,
        A=torch.eye(V),
        L_spatial=L_spatial,
        L_temporal=L_temporal,
        n_heads=HEADS,
        dropout=0.0,
    )
    model.eval()
    return model


def n_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


# --- the three parameters are independent -----------------------------------

def test_depths_are_independent():
    model = make_model(n_blocks=3, L_spatial=2, L_temporal=4)

    assert model.n_blocks == 3 and len(model.spatial) == 3 and len(model.temporal) == 3
    assert all(s.num_layers == 2 for s in model.spatial)
    assert all(t.num_layers == 4 for t in model.temporal)


def test_same_attention_layers_different_architecture():
    """Same attention-layer budget, different arrangement, different model."""
    interleaved = make_model(n_blocks=3, L_temporal=1)
    pipeline = make_model(n_blocks=1, L_temporal=3)

    assert len(interleaved.temporal) == 3 and interleaved.temporal[0].num_layers == 1
    assert len(pipeline.temporal) == 1 and pipeline.temporal[0].num_layers == 3
    assert n_params(interleaved) != n_params(pipeline)


# --- internal depth does not multiply the brackets --------------------------

def test_num_layers_stacks_encoder_only():
    """k encoder layers, but still exactly 2 convs and at most 1 PE module --
    the convs bracket the attention stack, not each layer."""
    for k in (1, 2, 3):
        cell = TransformerTemporalCell(HIDDEN, HIDDEN, n_heads=HEADS, num_layers=k)

        assert len(cell.encoder.layers) == k
        assert isinstance(cell.conv_pre, nn.Conv1d)
        assert isinstance(cell.conv_post, nn.Conv1d)
        assert sum(1 for m in cell.modules() if isinstance(m, nn.Conv1d)) == 2
        assert sum(1 for n, _ in cell.named_buffers() if "pos_encoding" in n) <= 1


def test_padding_zero_at_depth():
    torch.manual_seed(0)
    cell = TransformerTemporalCell(HIDDEN, HIDDEN, n_heads=HEADS, num_layers=3, dropout=0.0)
    cell.eval()
    T, real = 12, 5

    x = torch.randn(2, V, T, HIDDEN)
    mask = torch.zeros(2, T, dtype=torch.bool)
    mask[0, :real] = True
    mask[1, :] = True

    out = cell(x, mask)

    assert torch.all(out[0, :, real:, :] == 0.0)
    assert not torch.all(out[0, :, :real, :] == 0.0)


# --- block wiring ------------------------------------------------------------

def test_positional_encoding_on_first_block_only():
    model = make_model(n_blocks=3)

    assert model.temporal[0].pos_encoding is not None
    assert all(t.pos_encoding is None for t in model.temporal[1:])


def test_blocks_do_not_share_weights():
    model = make_model(n_blocks=2)

    assert model.spatial[0] is not model.spatial[1]
    assert model.temporal[0] is not model.temporal[1]
    assert id(model.spatial[0]) != id(model.spatial[1])

    for (n0, p0), (n1, p1) in zip(
        model.spatial[0].named_parameters(), model.spatial[1].named_parameters()
    ):
        assert n0 == n1
        assert p0 is not p1
        assert p0.data_ptr() != p1.data_ptr()


def test_model_forward_shapes_and_padding():
    model = make_model(n_blocks=2, L_spatial=2, L_temporal=2)
    N, T, real = 3, 10, 4

    x = torch.randn(N, T, V, C_IN)
    mask = torch.zeros(N, T, dtype=torch.bool)
    mask[0, :real] = True
    mask[1:, :] = True
    x = x.masked_fill(~mask[:, :, None, None], 0.0)

    logits = model(x, mask)

    assert logits.shape == (N, N_CLASSES)
    assert torch.isfinite(logits).all()


# --- seam projection rule ----------------------------------------------------


class DummySpatialHeads(DummySpatial):
    """Stands in for GAT: same contract, but takes n_heads like the real one."""

    def __init__(self, in_channels, out_channels, A, num_layers=1, n_heads=4, dropout=0.1):
        super().__init__(in_channels, out_channels, A, num_layers=num_layers, dropout=dropout)


class DummyTemporal(nn.Module):
    """Stands in for the BiLSTM cell: width-preserving, no add_pos_encoding."""

    def __init__(self, in_channels, out_channels, num_layers=1, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, x, mask):
        return self.proj(x)


def test_seam_projection_rule_is_uniform_across_configurations():
    """The rule -- project iff the widths differ -- must be the same in all four
    configurations. The modules it produces need not be, and at blocks 1+ every
    configuration already matches, so a projection there prevents no confound.
    """
    decisions = {}
    for spatial_cls in (DummySpatial, DummySpatialHeads):
        for temporal_cls in (TransformerTemporalCell, DummyTemporal):
            torch.manual_seed(0)
            model = STModel(
                spatial_cls=spatial_cls,
                temporal_cls=temporal_cls,
                n_blocks=3,
                C_in=C_IN,
                hidden=HIDDEN,
                n_classes=N_CLASSES,
                A=torch.eye(V),
                n_heads=HEADS,
                dropout=0.0,
            )
            key = (spatial_cls.__name__, temporal_cls.__name__)
            decisions[key] = [type(p).__name__ for p in model.seam_proj]

    assert len(set(map(tuple, decisions.values()))) == 1, decisions
    assert next(iter(decisions.values())) == ["Linear", "Identity", "Identity"]


def test_seam_projection_absent_where_widths_match():
    """C_in == hidden means no projection anywhere, including block 0."""
    torch.manual_seed(0)
    model = STModel(
        spatial_cls=DummySpatial,
        temporal_cls=TransformerTemporalCell,
        n_blocks=2,
        C_in=HIDDEN,          # same width as hidden
        hidden=HIDDEN,
        n_classes=N_CLASSES,
        A=torch.eye(V),
        n_heads=HEADS,
        dropout=0.0,
    )
    assert [type(p).__name__ for p in model.seam_proj] == ["Identity", "Identity"]


# --- readout -----------------------------------------------------------------


def test_readout_shape():
    model = make_model(n_blocks=2)
    N, T = 4, 9
    x = torch.randn(N, T, V, C_IN)
    mask = torch.ones(N, T, dtype=torch.bool)

    assert model(x, mask).shape == (N, N_CLASSES)


def test_readout_ignores_padding():
    """Same clip alone and padded inside a longer batch must give the same
    logits. If padding reaches the max, this diverges."""
    model = make_model(n_blocks=2)
    torch.manual_seed(3)
    short_len, long_len = 5, 12

    clip = torch.randn(short_len, V, C_IN)
    other = torch.randn(long_len, V, C_IN)

    logits_alone = model(clip.unsqueeze(0), torch.ones(1, short_len, dtype=torch.bool))

    x = torch.zeros(2, long_len, V, C_IN)
    x[0, :short_len] = clip
    x[1] = other
    mask = torch.zeros(2, long_len, dtype=torch.bool)
    mask[0, :short_len] = True
    mask[1, :] = True
    logits_batch = model(x, mask)

    torch.testing.assert_close(logits_alone[0], logits_batch[0], rtol=1e-5, atol=1e-6)


def test_readout_rejects_fully_padded_row():
    """A clip with no real frames is a collate_fn bug and must fail loudly,
    not return -inf on every channel."""
    model = make_model(n_blocks=1)
    N, T = 2, 6
    x = torch.zeros(N, T, V, C_IN)
    mask = torch.ones(N, T, dtype=torch.bool)
    mask[1, :] = False          # clip 1 is entirely padding

    with pytest.raises(ValueError, match="at least one real frame"):
        model(x, mask)


# --- the assembled model with the real cells ---------------------------------
#
# Everything above wires STModel with stand-in spatial cells. These run the four
# real spatial x temporal configurations end to end, because the properties that
# matter (padding, batch invariance, seam rule, no weight sharing) are properties
# of the assembly, not of any one cell.

from models.graph import N_NODES, build_adjacency          # noqa: E402
from models.model import masked_max_pool                   # noqa: E402
from models.spatial import GAT, GCN                         # noqa: E402
from models.temporal import BiLSTMTemporalCell              # noqa: E402

REAL_CONFIGS = [
    pytest.param(s, t, id=f"{s.__name__}-{t.__name__}")
    for s in (GCN, GAT)
    for t in (TransformerTemporalCell, BiLSTMTemporalCell)
]
REAL_HIDDEN, REAL_V = 64, N_NODES


def make_real_model(spatial_cls, temporal_cls, n_blocks=3, L_spatial=1, L_temporal=1):
    torch.manual_seed(0)
    model = STModel(
        spatial_cls=spatial_cls,
        temporal_cls=temporal_cls,
        n_blocks=n_blocks,
        C_in=C_IN,
        hidden=REAL_HIDDEN,
        n_classes=N_CLASSES,
        A=build_adjacency(),
        L_spatial=L_spatial,
        L_temporal=L_temporal,
        n_heads=HEADS,
        dropout=0.0,
    )
    model.eval()
    return model


@pytest.mark.parametrize("spatial_cls, temporal_cls", REAL_CONFIGS)
def test_real_model_padding_zero_after_every_block(spatial_cls, temporal_cls, monkeypatch):
    """The re-zero after each seam, observed where the next stage reads it.

    The seam LayerNorm maps an all-zero row to its bias, so with a non-zero bias
    the re-zero is load-bearing: without it these positions would read 0.3.
    The input's padded frames are deliberately noise, not zeros, so block 0's
    projection also writes into them.
    """
    import models.model as model_module

    n_blocks, N, T, real = 3, 2, 12, 5
    model = make_real_model(spatial_cls, temporal_cls, n_blocks=n_blocks)
    with torch.no_grad():
        for norm in model.seam_norm:
            norm.bias.fill_(0.3)

    seen = []
    for cell in model.spatial[1:]:
        cell.register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach().clone()))
    real_pool = model_module.masked_max_pool

    def capturing_pool(x, mask):
        seen.append(x.detach().clone())
        return real_pool(x, mask)

    monkeypatch.setattr(model_module, "masked_max_pool", capturing_pool)

    mask = torch.zeros(N, T, dtype=torch.bool)
    mask[0, :real] = True
    mask[1, :] = True
    logits = model(torch.randn(N, T, REAL_V, C_IN), mask)

    assert torch.isfinite(logits).all()
    assert len(seen) == n_blocks, "a block's output was not observed"
    for block, h in enumerate(seen):
        assert torch.all(h[0, real:] == 0.0), f"block {block} left padding non-zero"
        assert not torch.all(h[0, :real] == 0.0), f"block {block} zeroed real frames"


@pytest.mark.parametrize("spatial_cls, temporal_cls", REAL_CONFIGS)
def test_real_model_batch_invariance(spatial_cls, temporal_cls):
    """Same clip alone (T=5) and padded inside a longer batch (T=12) gives the
    same logits, in every configuration, through every block and the readout."""
    model = make_real_model(spatial_cls, temporal_cls)
    torch.manual_seed(1)
    short_len, long_len = 5, 12
    clip = torch.randn(short_len, REAL_V, C_IN)
    other = torch.randn(long_len, REAL_V, C_IN)

    with torch.no_grad():
        alone = model(clip.unsqueeze(0), torch.ones(1, short_len, dtype=torch.bool))

        x = torch.zeros(2, long_len, REAL_V, C_IN)
        x[0, :short_len] = clip
        x[1] = other
        mask = torch.zeros(2, long_len, dtype=torch.bool)
        mask[0, :short_len] = True
        mask[1, :] = True
        batched = model(x, mask)

    assert torch.allclose(alone[0], batched[0], rtol=1e-5, atol=1e-5), (
        (alone[0] - batched[0]).abs().max()
    )


def test_masked_max_pool_rejects_fully_padded_row():
    """The readout's own guard. test_readout_rejects_fully_padded_row goes
    through the model, where the first temporal cell raises before the readout
    is reached, so it does not exercise this check."""
    x = torch.randn(2, 6, V, HIDDEN)
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[1, :] = False
    with pytest.raises(ValueError, match="at least one real frame"):
        masked_max_pool(x, mask)


def test_seam_projection_rule_with_real_cells():
    """The stand-in version above cannot see what the real cells do to widths.
    With the real GCN/GAT and Transformer/BiLSTM, all four configurations must
    reach the same per-seam decision."""
    decisions = {}
    for param in REAL_CONFIGS:
        spatial_cls, temporal_cls = param.values
        model = make_real_model(spatial_cls, temporal_cls, n_blocks=3)
        decisions[param.id] = [type(p).__name__ for p in model.seam_proj]

    assert len(set(map(tuple, decisions.values()))) == 1, decisions
    assert next(iter(decisions.values())) == ["Linear", "Identity", "Identity"]


@pytest.mark.parametrize("spatial_cls, temporal_cls", REAL_CONFIGS)
def test_real_blocks_share_no_storage(spatial_cls, temporal_cls):
    """No tensor storage shared between blocks, in any part of a block."""
    model = make_real_model(spatial_cls, temporal_cls, n_blocks=3)

    def storages(block):
        parts = (model.spatial[block], model.temporal[block],
                 model.seam_norm[block], model.seam_proj[block])
        return {p.data_ptr() for part in parts for p in part.parameters()}

    blocks = [storages(b) for b in range(model.n_blocks)]
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            assert not blocks[i] & blocks[j], f"blocks {i} and {j} share weights"


@pytest.mark.parametrize("temporal_cls", [TransformerTemporalCell, BiLSTMTemporalCell])
def test_real_depth_arrangements_differ(temporal_cls):
    """(N=1, L_temporal=3) and (N=3, L_temporal=1) both build with the real
    cells, and are different models."""
    pipeline = make_real_model(GCN, temporal_cls, n_blocks=1, L_temporal=3)
    interleaved = make_real_model(GCN, temporal_cls, n_blocks=3, L_temporal=1)

    assert len(pipeline.temporal) == 1 and pipeline.temporal[0].num_layers == 3
    assert len(interleaved.temporal) == 3
    assert all(t.num_layers == 1 for t in interleaved.temporal)
    assert n_params(pipeline) != n_params(interleaved)
