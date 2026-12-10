"""COCO image-only self-supervision and optional multi-label probe data."""
import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
import torch


def transform(size, train=False):
    ops = ([T.RandomResizedCrop(size, scale=(0.5, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip()] if train else
           [T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size)])
    return T.Compose(ops + [T.ToTensor(), T.Normalize((.485,.456,.406), (.229,.224,.225))])


class CocoImages(Dataset):
    def __init__(self, root, split, size=224, train=False, limit=0):
        self.folder = Path(root) / split
        self.paths = sorted(p for p in self.folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if limit:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise FileNotFoundError(f"No images found in {self.folder}")
        self.transform = transform(size, train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


class CocoLabels(Dataset):
    def __init__(self, root, split, size, limit=0):
        root = Path(root)
        with (root / "annotations" / f"instances_{split}.json").open() as f:
            data = json.load(f)
        self.category_ids = sorted(c["id"] for c in data["categories"])
        index = {c: i for i, c in enumerate(self.category_ids)}
        self.images = sorted(data["images"], key=lambda x: x["id"])
        if limit:
            self.images = self.images[:limit]
        self.labels = {im["id"]: torch.zeros(len(index)) for im in self.images}
        for a in data["annotations"]:
            if a["image_id"] in self.labels:
                self.labels[a["image_id"]][index[a["category_id"]]] = 1
        self.folder = root / split
        self.transform = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                                    T.ToTensor(), T.Normalize((.485,.456,.406), (.229,.224,.225))])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        with Image.open(self.folder / im["file_name"]) as image:
            return self.transform(image.convert("RGB")), self.labels[im["id"]]
