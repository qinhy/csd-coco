"""Parameter-preserving conversion of the Meta DINOv3 ViT attention path."""
from copy import deepcopy
from types import MethodType
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .rope import appendable_rope


def _causal_attention(self, qkv, attn_bias=None, rope=None):
    if attn_bias is not None:
        raise ValueError("Unexpected attention bias in DINOv3 ViT")
    b, n, three_d = qkv.shape
    d = three_d // 3
    q, k, v = qkv.reshape(b, n, 3, self.num_heads, d // self.num_heads).unbind(2)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if rope is not None:
        q, k = self.apply_rope(q, k, rope)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(1, 2).reshape(b, n, d)


def enable_causal_attention(model: nn.Module) -> nn.Module:
    """Patch only the per-instance attention calculation, including forward_list.

    Keeps pretrained parameter names, QKV bias masking, RoPE and all prefix tokens.
    Does not mutate the teacher or global PyTorch functions.
    """
    blocks = getattr(model, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise TypeError("Expected an official DINOv3 ViT backbone")
    for block in blocks:
        attn = getattr(block, "attn", None)
        required = ("compute_attention", "apply_rope", "qkv", "num_heads")
        if attn is None or not all(hasattr(attn, x) for x in required):
            raise TypeError("Unsupported DINOv3 attention API; see README")
    for block in blocks:
        block.attn.compute_attention = MethodType(_causal_attention, block.attn)
    return model


def load_dinov3(repo: str, weights: str, arch: str = "dinov3_vits16") -> nn.Module:
    if not Path(repo, "hubconf.py").is_file():
        raise FileNotFoundError(f"Missing official DINOv3 checkout: {repo}")
    if not Path(weights).is_file():
        raise FileNotFoundError(f"Missing official pretrained weights: {weights}")
    model = torch.hub.load(str(Path(repo).resolve()), arch, source="local",
                           weights=str(Path(weights).resolve()), pretrained=True)
    return model


def forward_appendable(model, images, reference_hw=(14, 14)):
    """Run a full-image DINOv3 forward with fixed-reference patch positions."""
    patch_size = model.patch_size
    if images.shape[-2] % patch_size or images.shape[-1] % patch_size:
        raise ValueError("Image dimensions must be multiples of patch size")
    x, (height, width) = model.prepare_tokens_with_masks(images)
    rope = appendable_rope(model.rope_embed, H=height, W=width, reference_hw=reference_hw)
    for block in model.blocks:
        x = block(x, rope)
    return model.norm(x[:, 1 + model.n_storage_tokens:])


class PatchEncoder(nn.Module):
    """DDP-friendly forward, excluding CLS and storage/register tokens from loss."""
    def __init__(self, backbone, *, reference_hw=None):
        super().__init__()
        self.backbone = backbone
        self.reference_hw = tuple(reference_hw) if reference_hw is not None else None

    def forward(self, images):
        if self.reference_hw is not None:
            return forward_appendable(self.backbone, images, self.reference_hw)
        return self.backbone.forward_features(images)["x_norm_patchtokens"]


def make_pair(repo, weights, arch):
    teacher = load_dinov3(repo, weights, arch).eval().requires_grad_(False)
    student = enable_causal_attention(deepcopy(teacher).requires_grad_(True))
    return PatchEncoder(teacher).eval(), PatchEncoder(student).train()


def make_student(repo, weights, arch, checkpoint=None, causal=True):
    backbone = load_dinov3(repo, weights, arch)
    if causal:
        enable_causal_attention(backbone)
    state = None
    reference_hw = None
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "student" in state:
            reference_hw = state.get("config", {}).get("reference_hw")
    model = PatchEncoder(backbone, reference_hw=reference_hw)
    if state is not None:
        model.load_state_dict(state["student"] if "student" in state else state, strict=True)
    return model


def next_loss(h, y):
    if h.shape != y.shape or h.ndim != 3 or h.shape[1] < 2:
        raise ValueError(f"Expected matching [B,N>=2,D] tensors: {h.shape}, {y.shape}")
    return -F.cosine_similarity(h[:, :-1].float(), y[:, 1:].detach().float(), dim=-1).mean()


@torch.no_grad()
def causal_check(model, images, patch_size=16, atol=3e-5, rtol=3e-5):
    """Perturb only future patches, checking every output in the prefix."""
    if images.shape[-2] % patch_size or images.shape[-1] % patch_size:
        raise ValueError("Image dimensions must be multiples of patch size")
    was_training = model.training
    model.eval()
    try:
        b, c, height, width = images.shape
        rows, cols = height // patch_size, width // patch_size
        n = rows * cols
        if n < 2:
            raise ValueError("Need at least two patches")
        cut = max(1, n // 2)
        mask = (torch.arange(n, device=images.device).reshape(rows, cols) >= cut)
        mask = mask.repeat_interleave(patch_size, 0).repeat_interleave(patch_size, 1)
        changed = torch.where(mask[None, None], images + 2 * torch.randn_like(images), images)
        a, b_out = model(images), model(changed)
        torch.testing.assert_close(a[:, :cut], b_out[:, :cut], atol=atol, rtol=rtol)
        future = (a[:, cut:] - b_out[:, cut:]).abs().max().item()
        if future <= atol:
            raise AssertionError("Future outputs did not change; test is inconclusive")
        return {"prefix_max_abs_delta": (a[:, :cut] - b_out[:, :cut]).abs().max().item(),
                "future_max_abs_delta": future, "prefix_tokens": cut}
    finally:
        model.train(was_training)
