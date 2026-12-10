"""Interactive DINOv3 patch similarity viewer for original/causal/distilled models.

Place alongside model.py and data.py. Run as a script or package module.
Only one forward pass per model is needed for each image.

Controls: click a patch, arrow keys to move, H toggles hover, G toggles grid.
In compare mode, the last panel uses the student query against teacher tokens.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter, NullLocator
from matplotlib.widgets import Slider
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

if __package__:
    from .model import make_student
else:
    from model import make_student


PATCH_SIZE = 16
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]
MODES = {
    "original": "Original (bidirectional)",
    "mask-only": "Causal (pretrained weights)",
    "distilled": "Distilled causal student",
}


def prepare_image(path, size):
    # Reuse the exact inference/validation preprocessing from data.py.
    if __package__:
        from .data import transform
    else:
        from data import transform

    with Image.open(path) as image:
        x = transform(size, train=False)(image.convert("RGB"))
    # Display the actual model input, not the uncropped source image.
    rgb = (x * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    return x.unsqueeze(0), rgb


@torch.inference_mode()
def extract_tokens(args, mode, x):
    model = make_student(
        args.repo,
        args.weights,
        args.arch,
        checkpoint=args.checkpoint if mode == "distilled" else None,
        causal=mode != "original",
    ).eval().requires_grad_(False).to(args.device)

    # PatchEncoder.forward already returns x_norm_patchtokens [B, N, D].
    tokens = model(x.to(args.device))
    expected = (x.shape[-2] // PATCH_SIZE) * (x.shape[-1] // PATCH_SIZE)
    if tokens.ndim != 3 or tokens.shape[:2] != (1, expected):
        raise ValueError(
            f"Expected [1, {expected}, D] patch tokens, got {tuple(tokens.shape)}"
        )

    # LayerNorm output is not L2-normalized. Use FP32 cosine features.
    tokens = F.normalize(tokens[0].float(), dim=-1).cpu().contiguous()
    if not torch.isfinite(tokens).all():
        raise ValueError(f"Non-finite features from {mode}")
    print(f"{MODES[mode]}: {tuple(tokens.shape)}", flush=True)
    # No GPU model or feature cache is needed during interactive exploration.
    del model
    return tokens


def cosine_map(reference, target, index, rows, cols):
    """Both feature matrices are L2-normalized, in raster-scan patch order."""
    return (target @ reference[index]).clamp(-1, 1).reshape(rows, cols).numpy()


class PatchViewer:
    def __init__(self, rgb, features, *, vmin=-1., vmax=1., alpha=.60,
                 cmap="turbo", hover=False, query=None, name=""):
        self.rgb = rgb
        self.rows = rgb.shape[0] // PATCH_SIZE
        self.cols = rgb.shape[1] // PATCH_SIZE
        self.n = self.rows * self.cols
        self.features = features
        self.hover = hover
        self.grid_visible = True
        self.index = -1
        self.panels = [
            (MODES[mode] + "\nSelf similarity", mode, mode)
            for mode in features
        ]
        self.cross = "original" in features and "distilled" in features
        if self.cross:
            self.panels.append((
                "Prediction similarity\nStudent query → teacher grid",
                "distilled", "original",
            ))

        # 2x2 in compare mode; 1x2 for a single model.
        if len(self.panels) == 3:
            self.fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        else:
            self.fig, axes = plt.subplots(1, len(self.panels) + 1, figsize=(12, 6))
        self.axes = list(np.asarray(axes).ravel())
        self.fig.subplots_adjust(left=.045, right=.87, bottom=.12, top=.88,
                                 wspace=.12, hspace=.25)
        self.fig.suptitle(f"DINOv3 patch similarity | {name}", fontsize=14)
        try:
            self.fig.canvas.manager.set_window_title("DINOv3 patch viewer")
        except AttributeError:
            pass

        # Axes use token coordinates: patch (x, y) spans x±0.5, y±0.5.
        extent = (-.5, self.cols - .5, self.rows - .5, -.5)
        self.selection = []
        self.next_selection = []
        self.heatmaps = []
        self.norm = Normalize(vmin=vmin, vmax=vmax)
        for i, ax in enumerate(self.axes):
            ax.imshow(rgb, extent=extent, interpolation="nearest")
            ax.set_xlim(-.5, self.cols - .5)
            ax.set_ylim(self.rows - .5, -.5)
            ax.set_aspect("equal")
            ax.xaxis.set_major_locator(NullLocator())
            ax.yaxis.set_major_locator(NullLocator())
            ax.set_xticks(np.arange(-.5, self.cols, 1), minor=True)
            ax.set_yticks(np.arange(-.5, self.rows, 1), minor=True)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(which="both", length=0)
            ax.grid(True, which="minor", color="white", alpha=.23, linewidth=.4)

            if i == 0:
                ax.set_title("Model input | select a patch")
            else:
                ax.set_title(self.panels[i - 1][0], fontsize=10)
                heat = ax.imshow(
                    np.zeros((self.rows, self.cols), dtype=np.float32),
                    cmap=cmap, norm=self.norm, extent=extent,
                    interpolation="nearest", alpha=alpha,
                )
                self.heatmaps.append(heat)
            outline = Rectangle((-.5, -.5), 1, 1, fill=False,
                                edgecolor="white", linewidth=2, zorder=10)
            ax.add_patch(outline)
            self.selection.append(outline)

            # Student token i is trained to predict teacher token i+1.
            if self.cross and i in (0, len(self.axes) - 1):
                next_box = Rectangle((-.5, -.5), 1, 1, fill=False,
                                     edgecolor="#00ffff", linestyle="--",
                                     linewidth=2, zorder=11)
                ax.add_patch(next_box)
                self.next_selection.append(next_box)

        cax = self.fig.add_axes([.90, .28, .022, .46])
        self.fig.colorbar(self.heatmaps[0], cax=cax, label="Cosine similarity")
        self.status = self.fig.text(.5, .935, "", ha="center", fontsize=10)
        legend = "Click / arrows: select | H: hover | G: grid"
        if self.cross:
            legend += " | White: query | Cyan: expected next patch"
        self.fig.text(.5, .025, legend, ha="center", fontsize=9)
        slider_ax = self.fig.add_axes([.27, .065, .44, .026])
        self.opacity = Slider(slider_ax, "Overlay", 0., 1., valinit=alpha)
        self.opacity.on_changed(self.on_alpha)

        canvas = self.fig.canvas
        canvas.mpl_connect("button_press_event", self.on_click)
        canvas.mpl_connect("motion_notify_event", self.on_hover)
        canvas.mpl_connect("key_press_event", self.on_key)

        x, y = query if query is not None else (self.cols // 2, self.rows // 2)
        if not (0 <= x < self.cols and 0 <= y < self.rows):
            raise ValueError(f"Query {(x, y)} outside {self.cols}×{self.rows} grid")
        self.select(x, y)

    def select(self, x, y):
        index = y * self.cols + x
        if index == self.index:
            return
        self.index = index
        for outline in self.selection:
            outline.set_xy((x - .5, y - .5))

        for heat, (_, source, target) in zip(self.heatmaps, self.panels):
            heat.set_data(cosine_map(
                self.features[source], self.features[target],
                index, self.rows, self.cols,
            ))

        status = f"Patch (x={x}, y={y}) | index={index}/{self.n - 1}"
        if self.cross:
            if index + 1 < self.n:
                ny, nx = divmod(index + 1, self.cols)
                for outline in self.next_selection:
                    outline.set_xy((nx - .5, ny - .5))
                    outline.set_visible(True)
                score = torch.dot(self.features["distilled"][index],
                                  self.features["original"][index + 1]).clamp(-1, 1).item()
                status += f" | Next target ({nx}, {ny}): cosine={score:.3f}"
            else:
                for outline in self.next_selection:
                    outline.set_visible(False)
                status += " | Final token: no next-token training target"
        status += " | Hover: " + ("on" if self.hover else "off")
        self.status.set_text(status)
        self.fig.canvas.draw_idle()

    def event_patch(self, event):
        if event.inaxes not in self.axes or event.xdata is None or event.ydata is None:
            return None
        x, y = int(np.floor(event.xdata + .5)), int(np.floor(event.ydata + .5))
        return (x, y) if 0 <= x < self.cols and 0 <= y < self.rows else None

    def on_click(self, event):
        if event.button != 1:
            return
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and toolbar.mode:
            return
        patch = self.event_patch(event)
        if patch is not None:
            self.select(*patch)

    def on_hover(self, event):
        if self.hover:
            patch = self.event_patch(event)
            if patch is not None:
                self.select(*patch)

    def on_alpha(self, value):
        for heat in self.heatmaps:
            heat.set_alpha(value)
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        y, x = divmod(self.index, self.cols)
        offsets = {"left": (-1, 0), "right": (1, 0),
                   "up": (0, -1), "down": (0, 1)}
        if event.key in offsets:
            dx, dy = offsets[event.key]
            self.select(min(max(x + dx, 0), self.cols - 1),
                        min(max(y + dy, 0), self.rows - 1))
        elif event.key == "h":
            self.hover = not self.hover
            self.index = -1
            self.select(x, y)
        elif event.key == "g":
            self.grid_visible = not self.grid_visible
            for ax in self.axes:
                if self.grid_visible:
                    ax.grid(True, which="minor", color="white", alpha=.23, linewidth=.4)
                else:
                    ax.grid(False, which="minor")
            self.fig.canvas.draw_idle()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, help="Official DINOv3 local checkout")
    p.add_argument("--weights", required=True, help="Original DINOv3 weights")
    p.add_argument("--checkpoint", help="Distilled best.pt or last.pt")
    p.add_argument("--image", required=True)
    p.add_argument("--arch", default="dinov3_vits16")
    p.add_argument("--size", type=int, default=224, help="Square input; multiple of 16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mode", choices=["compare", *MODES], default="compare")
    p.add_argument("--vmin", type=float, default=-1.)
    p.add_argument("--vmax", type=float, default=1.)
    p.add_argument("--alpha", type=float, default=.60)
    p.add_argument("--cmap", default="turbo")
    p.add_argument("--hover", action="store_true")
    p.add_argument("--query", type=int, nargs=2, metavar=("X", "Y"),
                   help="Initial patch coordinates, not pixel coordinates")
    p.add_argument("--save", type=Path, help="Save initial view as an image")
    p.add_argument("--no-show", action="store_true", help="Skip GUI (for headless export)")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.mode in ("compare", "distilled") and not args.checkpoint:
        p.error("--checkpoint is required in compare/distilled mode")
    if args.size < PATCH_SIZE or args.size % PATCH_SIZE:
        p.error("--size must be a positive multiple of 16")
    if not -1 <= args.vmin < args.vmax <= 1:
        p.error("Require -1 <= vmin < vmax <= 1")
    if not 0 <= args.alpha <= 1:
        p.error("--alpha must be between 0 and 1")
    if args.no_show and args.save is None:
        p.error("--no-show requires --save")
    if args.query and not all(0 <= q < args.size // PATCH_SIZE for q in args.query):
        p.error("--query must lie inside the patch grid")
    if args.no_show:
        plt.switch_backend("Agg")

    x, rgb = prepare_image(args.image, args.size)
    modes = ["original", "distilled"] if args.mode == "compare" else [args.mode]
    features = {mode: extract_tokens(args, mode, x) for mode in modes}
    viewer = PatchViewer(rgb, features, vmin=args.vmin, vmax=args.vmax,
                         alpha=args.alpha, cmap=args.cmap, hover=args.hover,
                         query=args.query, name=Path(args.image).name)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        viewer.fig.savefig(args.save, dpi=160, bbox_inches="tight")
        print(f"Saved {args.save}", flush=True)
    if not args.no_show:
        plt.show()
    else:
        plt.close(viewer.fig)


if __name__ == "__main__":
    main()
