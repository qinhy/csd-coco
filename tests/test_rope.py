import math

import pytest
import torch
from torch import nn

from csd.rope import appendable_rope


class SeparateRoPE(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("periods", 100.0 ** (torch.arange(16) / 16))

    def forward(self, *, H, W):
        rows = torch.arange(0.5, H) / H
        cols = torch.arange(0.5, W) / W
        coords = 2 * torch.cartesian_prod(rows, cols) - 1
        angles = (2 * math.pi * coords[:, :, None] / self.periods).flatten(1).tile(2)
        return angles.sin(), angles.cos()


@pytest.mark.parametrize("grid", [(14, 14), (169, 113)])
def test_original_compatibility(grid):
    rope = SeparateRoPE().eval()
    height, width = grid
    expected = rope(H=height, W=width)
    actual = appendable_rope(rope, H=height, W=width, reference_hw=grid)
    for value, baseline in zip(actual, expected):
        torch.testing.assert_close(value, baseline)


def test_default_delegation():
    result = object()
    calls = []

    def upstream(**kwargs):
        calls.append(kwargs)
        return result

    assert appendable_rope(upstream, H=4, W=7) is result
    assert calls == [{"H": 4, "W": 7}]


def test_prefix_invariance():
    rope = SeparateRoPE()
    first = appendable_rope(rope, H=14, W=14, reference_hw=(14, 14))
    full = appendable_rope(rope, H=28, W=14, reference_hw=(14, 14))
    for prefix, combined in zip(first, full):
        torch.testing.assert_close(prefix, combined[:196])


def test_chunked_equivalence_in_fp32():
    rope = SeparateRoPE().bfloat16()
    ref = (14, 14)
    first = appendable_rope(rope, H=14, W=14, reference_hw=ref)
    second = appendable_rope(rope, H=14, W=14, reference_hw=ref, row_offset=14)
    full = appendable_rope(rope, H=28, W=14, reference_hw=ref)
    for prefix, suffix, combined in zip(first, second, full):
        assert combined.dtype == torch.float32
        torch.testing.assert_close(torch.cat((prefix, suffix)), combined)


@pytest.mark.parametrize("height,width,reference,offset", [
    (0, 14, (14, 14), 0),
    (14, -1, (14, 14), 0),
    (14, 14, (14, 14), -1),
    (14, 14, None, 1),
    (14, 14, (14, 0), 0),
])
def test_invalid_grid_or_offset(height, width, reference, offset):
    with pytest.raises(ValueError):
        appendable_rope(
            SeparateRoPE(), H=height, W=width, reference_hw=reference, row_offset=offset
        )
