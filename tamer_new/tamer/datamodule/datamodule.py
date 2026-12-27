import os
import pickle
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import lightning.pytorch as pl
import numpy as np
import torch
from torch import BoolTensor, FloatTensor
from torch.utils.data import DataLoader

from .dataset import HMEDataset
from .vocab import vocab

Data = List[Tuple[str, np.ndarray, List[str]]]


def data_iterator(
    data: Data,
    batch_size: int,
    max_size: int,
    is_train: bool,
    maxlen: int = 200,
):
    fname_batch, feature_batch, label_batch = [], [], []
    fname_total, feature_total, label_total = [], [], []
    biggest_image_size = 0

    data = list(data)
    data.sort(key=lambda x: x[1].shape[0] * x[1].shape[1])

    i = 0
    for fname, fea, lab in data:
        size = fea.shape[0] * fea.shape[1]
        if size > biggest_image_size:
            biggest_image_size = size
        batch_image_size = biggest_image_size * (i + 1)
        if is_train and len(lab) > maxlen:
            continue
        elif is_train and size > max_size:
            continue
        else:
            if (batch_image_size > max_size or i == batch_size) and i > 0:
                fname_total.append(fname_batch)
                feature_total.append(feature_batch)
                label_total.append(label_batch)
                i = 0
                biggest_image_size = size
                fname_batch, feature_batch, label_batch = [], [], []
            fname_batch.append(fname)
            feature_batch.append(fea)
            label_batch.append(lab)
            i += 1

    if fname_batch:
        fname_total.append(fname_batch)
        feature_total.append(feature_batch)
        label_total.append(label_batch)

    print(f"total {len(feature_total)} batches loaded (is_train={is_train})")
    return list(zip(fname_total, feature_total, label_total))


def extract_data(folder: str, dir_name: str) -> Data:
    with open(os.path.join(folder, dir_name, "images.pkl"), "rb") as f:
        images = pickle.load(f)
    with open(os.path.join(folder, dir_name, "caption.txt"), "r", encoding="utf-8") as f:
        captions = f.readlines()
    data: Data = []
    for line in captions:
        tmp = line.strip().split()
        if not tmp:
            continue
        img_name = tmp[0]
        formula = tmp[1:]
        data.append((img_name, images[img_name], formula))
    print(f"Extract data from: {dir_name}, size: {len(data)}")
    return data


@dataclass
class Batch:
    img_bases: List[str]
    imgs: FloatTensor
    mask: BoolTensor
    indices: List[List[int]]

    def __len__(self) -> int:
        return len(self.img_bases)

    def to(self, device) -> "Batch":
        return Batch(
            img_bases=self.img_bases,
            imgs=self.imgs.to(device),
            mask=self.mask.to(device),
            indices=self.indices,
        )


def collate_fn(batch):
    assert len(batch) == 1
    fnames, images_x, raw_labels = batch[0]
    seqs_y = [vocab.words2indices(x) for x in raw_labels]

    heights_x = [s.size(1) for s in images_x]
    widths_x = [s.size(2) for s in images_x]

    n_samples = len(heights_x)
    max_h = max(heights_x)
    max_w = max(widths_x)

    x = torch.zeros(n_samples, 1, max_h, max_w, dtype=images_x[0].dtype)
    x_mask = torch.ones(n_samples, max_h, max_w, dtype=torch.bool)
    for idx, s_x in enumerate(images_x):
        x[idx, :, : heights_x[idx], : widths_x[idx]] = s_x
        x_mask[idx, : heights_x[idx], : widths_x[idx]] = False

    return Batch(fnames, x, x_mask, seqs_y)


class HMEDatamodule(pl.LightningDataModule):
    def __init__(
        self,
        folder: str = "data/crohme",
        test_folder: str = "2014",
        max_size: int = 320000,
        scale_to_limit: bool = True,
        train_batch_size: int = 8,
        eval_batch_size: int = 4,
        num_workers: int = 4,
        scale_aug: bool = False,
        val_split_ratio: float = 0.0,
        val_split_seed: int = 42,
    ) -> None:
        super().__init__()
        self.folder = folder
        self.test_folder = str(test_folder)
        self.max_size = int(max_size)
        self.scale_to_limit = scale_to_limit
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        self.scale_aug = scale_aug
        self.val_split_ratio = float(val_split_ratio)
        self.val_split_seed = int(val_split_seed)

        vocab.init(os.path.join(self.folder, "dictionary.txt"))
        print(
            f"Loaded vocab ({len(vocab)} tokens) from: {self.folder} | "
            f"val_split_ratio={self.val_split_ratio}"
        )

    def _split_train_val(self, train_data: Data) -> Tuple[Data, Data]:
        rng = random.Random(self.val_split_seed)
        indices = list(range(len(train_data)))
        rng.shuffle(indices)
        n_val = max(1, int(round(len(train_data) * self.val_split_ratio)))
        val_idx = set(indices[:n_val])
        new_train = [d for i, d in enumerate(train_data) if i not in val_idx]
        new_val = [d for i, d in enumerate(train_data) if i in val_idx]
        print(
            f"Independent split (seed={self.val_split_seed}): "
            f"train={len(new_train)}, val={len(new_val)}"
        )
        return new_train, new_val

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in ("fit", None):
            full_train = extract_data(self.folder, "train")
            if self.val_split_ratio > 0.0:
                train_raw, val_raw = self._split_train_val(full_train)
            else:
                train_raw = full_train
                val_raw = extract_data(self.folder, self.test_folder)

            self.train_dataset = HMEDataset(
                data_iterator(train_raw, self.train_batch_size, self.max_size, True),
                is_train=True,
                scale_aug=self.scale_aug,
                scale_to_limit=self.scale_to_limit,
            )
            self.val_dataset = HMEDataset(
                data_iterator(val_raw, self.eval_batch_size, self.max_size, False),
                is_train=False,
                scale_aug=False,
                scale_to_limit=self.scale_to_limit,
            )

        if stage in ("test", None):
            test_raw = extract_data(self.folder, self.test_folder)
            self.test_dataset = HMEDataset(
                data_iterator(test_raw, self.eval_batch_size, self.max_size, False),
                is_train=False,
                scale_aug=False,
                scale_to_limit=self.scale_to_limit,
            )

    def _loader_kwargs(self, shuffle: bool) -> dict:
        kw = {
            "shuffle": shuffle,
            "num_workers": self.num_workers,
            "collate_fn": collate_fn,
            "pin_memory": torch.cuda.is_available(),
        }
        if self.num_workers > 0:
            kw["persistent_workers"] = True
        return kw

    def train_dataloader(self):
        return DataLoader(self.train_dataset, **self._loader_kwargs(shuffle=True))

    def val_dataloader(self):
        return DataLoader(self.val_dataset, **self._loader_kwargs(shuffle=False))

    def test_dataloader(self):
        return DataLoader(self.test_dataset, **self._loader_kwargs(shuffle=False))
