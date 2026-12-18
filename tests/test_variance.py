"""Unit tests for corenet.models.variance.TensorVariance."""

from __future__ import annotations

import pytest
import torch

from corenet.models.variance import TensorVariance


def test_single_batch_matches_torch() -> None:
    torch.manual_seed(0)
    x = torch.randn(128, 1, 3, 8)
    tv = TensorVariance(x)
    assert torch.allclose(tv.mean, x.mean(dim=0, keepdim=True), atol=1e-6)
    assert torch.allclose(
        tv.variance, x.var(dim=0, unbiased=False, keepdim=True), atol=1e-6
    )
    assert torch.allclose(
        tv.variance_unbiased, x.var(dim=0, unbiased=True, keepdim=True), atol=1e-6
    )


def test_chunked_accumulation_matches_full_batch() -> None:
    torch.manual_seed(1)
    x = torch.randn(300, 1, 1, 12) * 3.5 + 7.0
    full = TensorVariance(x)
    acc = TensorVariance()
    for chunk in torch.split(x, [17, 53, 1, 99, 130]):
        acc += TensorVariance(chunk)
    assert torch.allclose(acc.mean, full.mean, rtol=1e-5, atol=1e-5)
    assert torch.allclose(acc.variance, full.variance, rtol=1e-5, atol=1e-5)
    assert torch.allclose(
        acc.variance_unbiased, full.variance_unbiased, rtol=1e-5, atol=1e-5
    )


def test_empty_identity_and_commutativity() -> None:
    torch.manual_seed(2)
    a = TensorVariance(torch.randn(40, 4))
    b = TensorVariance(torch.randn(60, 4) + 2.0)
    empty = TensorVariance()

    left = empty + a
    right = a + empty
    assert torch.equal(left.mean, a.mean)
    assert torch.equal(right.mean, a.mean)
    assert torch.equal(left.variance, a.variance)
    assert torch.equal(right.variance, a.variance)

    ab = a + b
    ba = b + a
    assert torch.allclose(ab.mean, ba.mean, atol=1e-6)
    assert torch.allclose(ab.variance, ba.variance, atol=1e-6)
    assert torch.allclose(ab.variance_unbiased, ba.variance_unbiased, atol=1e-6)


def test_large_offset_numerical_stability() -> None:
    """Parallel Chan's algorithm stays accurate when data has a large constant offset."""
    torch.manual_seed(3)
    noise = torch.randn(200, 5)
    x = noise + 1e4
    acc = TensorVariance()
    for chunk in torch.chunk(x, 5):
        acc += TensorVariance(chunk)
    assert torch.allclose(acc.mean, x.mean(dim=0, keepdim=True), rtol=1e-5, atol=1e-3)
    assert torch.allclose(
        acc.variance_unbiased,
        noise.var(dim=0, unbiased=True, keepdim=True),
        rtol=1e-3,
        atol=1e-3,
    )


def test_add_unsupported_type_returns_not_implemented() -> None:
    tv = TensorVariance(torch.randn(10, 3))
    assert tv.__add__(42) is NotImplemented
    with pytest.raises(TypeError):
        _ = tv + 42
