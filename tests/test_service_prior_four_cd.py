import pytest
import torch

from src.service.modeling.prior_four_cd import CrossModalCorrection, LatticeCorrection

_MODALITIES = (slice(0, 3), slice(3, 8), slice(8, 12))


def _context(batch=3):
    context = torch.ones(batch, 4, 28)
    context[..., :12] = torch.arange(48).reshape(4, 12) / 48
    return context


def _cross_modal(isolate_target):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return CrossModalCorrection(16, 2, 4, isolate_target)


@pytest.mark.parametrize(
    "module_factory",
    [
        lambda: _cross_modal(True),
        lambda: _cross_modal(False),
        lambda: LatticeCorrection(4, True),
        lambda: LatticeCorrection(4, False),
    ],
    ids=["C", "C-all", "D", "D-free"],
)
def test_initial_correction_is_zero_with_usable_history(module_factory):
    values, logits = module_factory()(_context(), torch.ones(3, 32))
    assert values.shape == (3, 12)
    assert logits.shape == (3, 3)
    assert torch.count_nonzero(values) == torch.count_nonzero(logits) == 0


@pytest.mark.parametrize("target", range(3))
def test_cross_modal_target_isolation_and_all_control(target):
    isolated = _cross_modal(True)
    control = _cross_modal(False)
    with torch.no_grad():
        for head in isolated.output_projections:
            head.weight.fill_(0.25)
            head.bias.fill_(0.5)
    control.load_state_dict(isolated.state_dict())
    context = _context(batch=2)
    hidden = torch.zeros(2, 32, requires_grad=True)
    fields = _MODALITIES[target]
    masks = slice(fields.start + 12, fields.stop + 12)
    expected = isolated(context, hidden)[0][:, fields]
    all_expected = control(context, hidden)[0][:, fields]
    for perturb in (fields, masks, 24 + target):
        changed = context.clone()
        changed[:, :, perturb] = 0 if perturb != fields else 10
        for mode in (True, False):
            isolated.train(mode)
            actual = isolated(changed, hidden + 1000)[0][:, fields]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.allclose(control(changed, hidden)[0][:, fields], all_expected)

    differentiable = context.requires_grad_()
    delta, logits = isolated(differentiable, hidden)
    delta[:, fields].sum().backward()
    assert hidden.grad is None
    assert torch.count_nonzero(differentiable.grad[..., fields]) == 0
    assert torch.count_nonzero(logits) == 0
    source = _MODALITIES[(target + 1) % 3]
    assert torch.count_nonzero(differentiable.grad[..., source]) > 0
    grad = isolated.source_projections[(target + 1) % 3].weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_cross_modal_never_passes_all_masked_rows_to_attention():
    model = _cross_modal(True)
    context = _context()
    context[0, :, 27] = 0
    context[1, :, 25:27] = 0
    context[2, :2, 27] = 0
    context[2, :2, :12] = torch.nan
    with torch.no_grad():
        for head in model.output_projections:
            head.bias.fill_(2)

    def verify_mask(_module, _args, kwargs):
        assert (~kwargs["key_padding_mask"]).any(dim=1).all()

    with model.attention.register_forward_pre_hook(verify_mask, with_kwargs=True):
        values, logits = model(context, torch.zeros(3, 32))
    expected = torch.tensor([[False, False, False], [False, True, True], [True, True, True]])
    diagnostic = model.diagnostics(context)
    assert diagnostic["source_mask"].shape == (3, 3, 4, 3)
    assert not diagnostic["source_mask"][2, :, :2].any()
    torch.testing.assert_close(diagnostic["has_source"], expected)
    torch.testing.assert_close(
        values, expected.repeat_interleave(torch.tensor([3, 5, 4]), dim=1) * 2.0
    )
    assert torch.count_nonzero(logits) == 0


def test_lattice_selects_each_fields_latest_same_window_pair_and_interpolates():
    lattice = LatticeCorrection(4, False)
    context = torch.zeros(2, 4, 28)
    context[0, :3, 27] = 1
    context[1, :, 27] = 1
    context[:, :, 24:26] = 1
    context[0, [0, 2, 3], 15] = 1
    context[0, 0, [1, 13]] = torch.tensor([0.0, 1.0])
    context[0, 1, [2, 14]] = torch.tensor([1.0, 1.0])
    context[0, 2, [0, 12]] = torch.tensor([torch.logit(torch.tensor(0.25)), 1.0])
    context[0, 3, 12:15] = 1
    context[0, [0, 2], 3] = torch.logit(torch.tensor([0.25, 0.5]))
    context[1, 0, 12:15] = 1
    context[1, 1, 15] = 1
    with torch.no_grad():
        axis = torch.arange(4.0)
        lattice.vertices.copy_(1 + 2 * axis[:, None] + 3 * axis + axis[:, None] * axis)
    diagnostic = lattice.diagnostics(context)
    torch.testing.assert_close(diagnostic["pair_index"], torch.tensor([[2, 0, -1], [-1, -1, -1]]))
    torch.testing.assert_close(diagnostic["pair_valid"], diagnostic["pair_index"] >= 0)
    torch.testing.assert_close(
        diagnostic["grid_coordinates"][0, :2], torch.tensor([[0.5, 0.25], [0.25, 0.5]])
    )
    before = lattice.vertices.detach().clone()
    values, logits = lattice(context, torch.zeros(2, 32))
    values.sum().backward()
    torch.testing.assert_close(values[0, :3], torch.tensor([7.375, 8.125, 0.0]))
    assert torch.count_nonzero(values[1]) == torch.count_nonzero(values[:, 3:]) == 0
    assert torch.count_nonzero(logits) == 0
    torch.testing.assert_close(lattice.vertices, before)
    assert torch.isfinite(lattice.vertices.grad).all()
    torch.testing.assert_close(lattice.vertices.grad.sum((1, 2)), torch.tensor([1.0, 1.0, 0.0]))


def test_lattice_projection_is_columnwise_and_keeps_free_control_unchanged():
    projected = LatticeCorrection(4, True)
    free = LatticeCorrection(4, False)
    column_offsets = torch.tensor([0.0, -4.0, 2.0, 1.0])
    descending = torch.tensor([2.0, 0.0, 3.0, 1.0])[:, None] + column_offsets
    with torch.no_grad():
        projected.vertices.copy_(descending)
    free.load_state_dict(projected.state_dict())
    projected.project_()
    free.project_()
    expected = torch.tensor([1.0, 1.0, 2.0, 2.0])[:, None] + column_offsets
    torch.testing.assert_close(projected.vertices, expected.expand_as(projected.vertices))
    torch.testing.assert_close(free.vertices, descending.expand_as(free.vertices))

    coordinates = torch.tensor([0.0, 0.1, 1 / 3, 0.5, 2 / 3, 0.9, 1.0])
    context = _context(len(coordinates))
    context[:, -1, 3] = torch.logit(coordinates)
    context[:, -1, :3] = torch.logit(torch.tensor([0.0, 0.4, 1.0]))
    hidden = torch.zeros(len(context), 32)
    assert (free(context, hidden)[0][:, :3].diff(dim=0) < 0).any()
    for update in (None, torch.arange(48).reshape(3, 4, 4).flip(1), descending):
        if update is not None:
            with torch.no_grad():
                projected.vertices.add_(update)
            projected.project_()
        values = projected(context, hidden)[0][:, :3]
        assert torch.isfinite(values).all()
        assert (values.diff(dim=0) >= -1e-6).all()
        torch.testing.assert_close(values[0, 0], projected.vertices[0, 0, 0])
        torch.testing.assert_close(values[-1, 2], projected.vertices[2, -1, -1])
