"""
dataset.py
----------
Loads the Pumpkin Leaf Disease dataset using torchvision's ImageFolder
and splits it into train / val / test DataLoaders.

Expected folder layout:

    dataset/
        Bacterial_Leaf_Spot/
            img1.jpg
            img2.jpg
            ...
        Downy_Mildew/
            ...
        Healthy/
            ...
        Mosaic_Virus/
            ...
        Powdery_Mildew/
            ...

Download the dataset from Kaggle (e.g. search "Pumpkin Leaf Disease
Dataset") and place/extract it so the folder structure above is at
PROJECT_ROOT/dataset/. Rename class folders if needed to match
config.CLASS_NAMES exactly.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import config


def get_transforms(train: bool):
    """Return torchvision transforms for train or eval mode."""
    if train:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])


def get_dataloaders():
    """
    Build train/val/test DataLoaders from config.DATASET_DIR.

    Returns:
        train_loader, val_loader, test_loader, class_names (list[str])
    """
    torch.manual_seed(config.SEED)

    # Load once with eval-style transform just to compute the split sizes
    # and class list; we'll rebuild train subset with augmentation below.
    base_dataset = datasets.ImageFolder(config.DATASET_DIR)
    class_names = base_dataset.classes

    if class_names != config.CLASS_NAMES:
        print("WARNING: dataset folder classes do not match config.CLASS_NAMES.")
        print(f"  Found in dataset (alphabetical): {class_names}")
        print(f"  config.CLASS_NAMES:               {config.CLASS_NAMES}")
        print("  -> Update config.CLASS_NAMES to match, or rename folders.")

    n_total = len(base_dataset)
    n_val = int(n_total * config.VAL_SPLIT)
    n_test = int(n_total * config.TEST_SPLIT)
    n_train = n_total - n_val - n_test

    train_subset, val_subset, test_subset = random_split(
        base_dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(config.SEED)
    )

    # Wrap each subset with the right transform by creating fresh
    # ImageFolder instances that share the same underlying samples list,
    # then applying transforms via a thin wrapper.
    train_ds = _TransformedSubset(train_subset, get_transforms(train=True))
    val_ds = _TransformedSubset(val_subset, get_transforms(train=False))
    test_ds = _TransformedSubset(test_subset, get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                               shuffle=True, num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=config.NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE,
                              shuffle=False, num_workers=config.NUM_WORKERS)

    print(f"Dataset loaded: {n_total} images | "
          f"train={n_train} val={n_val} test={n_test} | classes={class_names}")

    return train_loader, val_loader, test_loader, class_names


class _TransformedSubset(torch.utils.data.Dataset):
    """Applies a given transform on top of a random_split Subset,
    overriding whatever transform the base ImageFolder had (None)."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        # base_dataset had no transform, so img is a PIL Image here
        img = self.transform(img)
        return img, label
