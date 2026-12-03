
import os
import json
import pickle
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from data.cub import get_cub_datasets

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)

_TRAIN_TF = transforms.Compose([
    transforms.Resize(int(224 / 0.875), interpolation=3),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(),
    transforms.ToTensor(),
    transforms.Normalize(mean=torch.tensor(_MEAN), std=torch.tensor(_STD)),
])
_TEST_TF = transforms.Compose([
    transforms.Resize(int(224 / 0.875), interpolation=3),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=torch.tensor(_MEAN), std=torch.tensor(_STD)),
])


class SupportDataset(Dataset):

    def __init__(self, base, uq_to_row, O):
        self.base = base
        self.uq_to_row = uq_to_row
        self.O = O

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, target, uq = self.base[idx]
        row = self.uq_to_row[int(uq)]
        return img, self.O[row], target, row


class PlainDataset(Dataset):

    def __init__(self, base, uq_to_row=None):
        self.base = base
        self.uq_to_row = uq_to_row

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, target, uq = self.base[idx]
        key = self.uq_to_row[int(uq)] if self.uq_to_row is not None else int(uq)
        return img, target, key


def _select(datasets, split_train_val):
    if split_train_val:
        if datasets.get("val") is None:
            raise ValueError("this dataset loader does not provide a validation split")
        return datasets["train_labelled"], datasets["val"]
    return datasets["train_labelled"], datasets["train_unlabelled"]


def _cub_split(split_train_val=False):
    split_path = os.path.join(REPO_ROOT, "data", "ssb_splits", "cub_osr_splits.pkl")
    with open(split_path, "rb") as f:
        ci = pickle.load(f)
    known = list(ci["known_classes"])
    osc = ci["unknown_classes"]
    unknown = list(osc["Hard"]) + list(osc["Medium"]) + list(osc["Easy"])
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_cub_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF,
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _scars_split(split_train_val=False):
    from data.stanford_cars import get_scars_datasets

    split_path = os.path.join(REPO_ROOT, "data", "ssb_splits", "scars_osr_splits.pkl")
    with open(split_path, "rb") as f:
        ci = pickle.load(f)
    known = list(ci["known_classes"])
    osc = ci["unknown_classes"]
    unknown = list(osc["Hard"]) + list(osc["Medium"]) + list(osc["Easy"])
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_scars_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF,
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _pets_split(split_train_val=False):
    from data.pets import get_oxford_pets_datasets

    known = list(range(19))
    unknown = list(range(19, 37))
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_oxford_pets_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF,
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _food_split(split_train_val=False):
    from data.food101 import get_food_101_datasets

    known = list(range(51))
    unknown = list(range(51, 101))
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_food_101_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF,
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _animal_split(split_train_val=False):
    from data.inaturalist import get_inaturalist_animalia_datasets

    known = list(range(39))
    unknown = list(range(39, 77))
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_inaturalist_animalia_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF,
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _arachnida_split(split_train_val=False):
    from data.inaturalist import get_inaturalist_subset_datasets

    known = list(range(28))
    unknown = list(range(28, 56))
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_inaturalist_subset_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF, subclassname='Arachnida',
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _mollusca_split(split_train_val=False):
    from data.inaturalist import get_inaturalist_subset_datasets

    known = list(range(47))
    unknown = list(range(47, 93))
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_inaturalist_subset_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF, subclassname='Mollusca',
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


def _fungi_split(split_train_val=False):
    from data.inaturalist import get_inaturalist_subset_datasets

    known = list(range(61))
    unknown = list(range(61, 121))
    n_known = len(known)

    remap = {c: i for i, c in enumerate(known + unknown)}
    target_transform = lambda x: remap[x]

    datasets = get_inaturalist_subset_datasets(
        train_transform=_TRAIN_TF, test_transform=_TEST_TF, subclassname='Fungi',
        train_classes=known, prop_train_labels=0.5, split_train_val=split_train_val, seed=0,
    )
    return _select(datasets, split_train_val) + (n_known, remap, target_transform)


_SPLITTERS = {"cub": _cub_split, "scars": _scars_split,
              "pets": _pets_split, "food": _food_split,
              "animal": _animal_split, "inaturalist_animalia": _animal_split,
              "inaturalist_arachnida": _arachnida_split,
              "inaturalist_mollusca": _mollusca_split,
              "inaturalist_fungi": _fungi_split}


def load_data(dataset="cub", attr_npy=None, split_train_val=False):
    if dataset not in _SPLITTERS:
        raise ValueError(f"Unsupported dataset: {dataset} (choose from {sorted(_SPLITTERS)})")

    labelled, unlabelled, n_known, remap, target_transform = _SPLITTERS[dataset](split_train_val=split_train_val)

    unlabelled = deepcopy(unlabelled)
    unlabelled.transform = _TEST_TF
    if target_transform is not None:
        for d in (labelled, unlabelled):
            d.target_transform = target_transform

    labelled_eval = deepcopy(labelled)
    labelled_eval.transform = _TEST_TF

    labelled.transform = _TRAIN_TF

    if attr_npy is not None:
        npy_path = attr_npy
        meta_path = attr_npy.replace(".npy", "_meta.json")
    else:
        npy_path = os.path.join(REPO_ROOT, "attrs_gen", "out", "matrix_label", f"{dataset}.npy")
        meta_path = os.path.join(REPO_ROOT, "attrs_gen", "out", "matrix_label", f"{dataset}_meta.json")
    O = np.load(npy_path).astype(np.float32)
    meta = json.load(open(meta_path, encoding="utf-8"))
    uq_to_row = {r["uq_idx"]: r["row"] for r in meta["rows"]}
    row_class = np.array([remap[r["class_id"]] for r in meta["rows"]], dtype=np.int64)
    fit_rows = [uq_to_row[int(u)] for u in labelled.uq_idxs]
    concept_counts = O[fit_rows].sum(0)

    O = torch.from_numpy(O)

    support_train = SupportDataset(labelled, uq_to_row, O)
    support_eval = PlainDataset(labelled_eval, uq_to_row)
    query = PlainDataset(unlabelled, uq_to_row=None)

    info = dict(
        n_known=n_known,
        n_attr=O.shape[1],
        O=O,
        row_class=torch.from_numpy(row_class),
        concept_counts=torch.from_numpy(concept_counts),
        n_fit=len(fit_rows),
    )
    return support_train, support_eval, query, info
