"""Fixed-reference rotary positions for Meta DINOv3."""

import math

import torch


def appendable_rope(rope, H: int, W: int, *,
                    reference_hw: tuple[int, int] | None = None,
                    row_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return row-major sin and cos tensors of shape [H * W, head_dim].

    With a fixed reference grid, row_offset counts previously processed patch
    rows. Without a reference grid, delegate to the original embedding.
    """
    if H <= 0 or W <= 0 or row_offset < 0:
        raise ValueError("Invalid patch grid or offset")
    if reference_hw is None:
        if row_offset != 0:
            raise ValueError("row_offset requires reference_hw")
        return rope(H=H, W=W)

    ref_h, ref_w = reference_hw
    if ref_h <= 0 or ref_w <= 0:
        raise ValueError("Invalid reference grid")

    device = rope.periods.device
    rows = torch.arange(H, device=device, dtype=torch.int64) + row_offset
    cols = torch.arange(W, device=device, dtype=torch.int64)
    y = 2.0 * ((rows.float() + 0.5) / ref_h) - 1.0
    x = 2.0 * ((cols.float() + 0.5) / ref_w) - 1.0
    coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1).reshape(-1, 2)
    phase = (2.0 * math.pi * coords[..., None] / rope.periods.float()).flatten(1)
    phase = torch.cat((phase, phase), dim=-1)
    return phase.sin(), phase.cos()
