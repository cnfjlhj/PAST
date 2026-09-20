import pytest

from core.nuclear_norm import nuclear_norm_diversity_loss
from core.uncertainty import (
    full_vocabulary_true_mi,
    generated_token_rmi,
    member_disagreement_metrics,
    top_fraction_mean,
)


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.runtime


def test_true_mi_is_zero_for_identical_members_and_positive_for_disagreement():
    identical = torch.tensor([[[3.0, 0.0], [0.0, 3.0]]] * 3)
    zero_mi, zero_tokens = full_vocabulary_true_mi(identical, top_fraction=None)
    assert zero_mi.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(zero_tokens, torch.zeros_like(zero_tokens), atol=1e-6)

    disagree = torch.tensor([
        [[8.0, -8.0], [8.0, -8.0]],
        [[-8.0, 8.0], [-8.0, 8.0]],
    ])
    positive_mi, per_token = full_vocabulary_true_mi(disagree, top_fraction=None)
    assert positive_mi.item() > 0.6
    assert torch.all(per_token > 0.6)


def test_generated_token_rmi_and_disagreement_metrics_detect_member_divergence():
    identical = torch.tensor([[-0.2, -0.4], [-0.2, -0.4]])
    assert generated_token_rmi(identical).item() == pytest.approx(0.0, abs=1e-7)
    divergent = torch.tensor([[-0.01, -4.0], [-4.0, -0.01]])
    assert generated_token_rmi(divergent).item() > 1.0
    metrics = member_disagreement_metrics(divergent)
    assert metrics["max_token_disagreement"] > 0
    assert metrics["mean_token_disagreement"] > 0


def test_top_fraction_mean_validates_contract():
    values = torch.tensor([1.0, 2.0, 10.0, 3.0])
    assert top_fraction_mean(values, 0.5).item() == pytest.approx(6.5)
    with pytest.raises(ValueError):
        top_fraction_mean(values, 0.0)


def test_nuclear_norm_loss_has_gradients_for_every_member_and_zero_coef_is_external_noop():
    a0 = torch.tensor([[1.0, 0.0]], requires_grad=True)
    a1 = torch.tensor([[0.0, 1.0]], requires_grad=True)
    loss, nuclear, frobenius = nuclear_norm_diversity_loss({"q_proj": [a0, a1]})
    assert loss.item() < 0
    assert nuclear > 0
    assert frobenius > 0
    (0.1 * loss).backward()
    assert a0.grad is not None and torch.isfinite(a0.grad).all()
    assert a1.grad is not None and torch.isfinite(a1.grad).all()

    base = torch.tensor(2.0, requires_grad=True)
    combined = base + 0.0 * loss.detach()
    assert combined.item() == pytest.approx(2.0)


def test_nuclear_norm_rejects_partial_or_single_member_cohorts():
    with pytest.raises(ValueError, match="K >= 2"):
        nuclear_norm_diversity_loss({"q_proj": [torch.ones(1, 2)]})
    with pytest.raises(ValueError, match="same K"):
        nuclear_norm_diversity_loss({"q_proj": [torch.ones(1, 2), torch.ones(1, 2)], "k_proj": [torch.ones(1, 2)]})
