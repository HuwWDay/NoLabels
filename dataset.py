"""
dataset.py: Stream generator for Coloured MNIST with configurable Virtual
and Real concept drift partitioned into Dirichlet-distributed weakly supervised bags.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


class BaggedDataset(Dataset):
    """
    Dataset wrapper holding instances partitioned into K bags with class proportion priors.
    """
    def __init__(self, data: torch.Tensor, targets: torch.Tensor, bag_indices: list[np.ndarray], priors: torch.Tensor):
        self.data = data
        self.targets = targets
        self.bag_indices = bag_indices
        self.priors = priors  # Shape: (K, C)

        # Precompute flat instance-to-bag index map
        self.instance_to_bag = np.zeros(len(data), dtype=np.int64)
        for bag_idx, indices in enumerate(bag_indices):
            self.instance_to_bag[indices] = bag_idx

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        return (
            self.data[idx],
            self.targets[idx],
            self.instance_to_bag[idx],
            idx
        )


class ColouredMNISTStream:
    """
    Generates multi-task streaming partitions with Virtual (hue shift)
    and Real (label-swapping) drift.
    """
    def __init__(self, root: str = "./data", num_classes: int = 10):
        self.num_classes = num_classes
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        self.raw_train = datasets.MNIST(root, train=True, download=True, transform=transform)
        self.raw_test = datasets.MNIST(root, train=False, download=True, transform=transform)

    @staticmethod
    def _apply_hue_color(images: torch.Tensor, base_hue_deg: float, sigma_deg: float = 15.0) -> torch.Tensor:
        """
        Applies virtual drift by tinting grayscale images with an RGB palette
        centered at a specified HSV hue.
        """
        n, _, h, w = images.shape
        # Sample random hue per image around base_hue_deg
        hues = (np.random.normal(base_hue_deg, sigma_deg, size=(n, 1, 1)) % 360.0) / 60.0
        c = 1.0
        x = c * (1.0 - np.abs(np.fmod(hues, 2.0) - 1.0))
        
        rgb = np.zeros((n, 3, 1, 1), dtype=np.float32)
        cond = hues.astype(int)
        for i in range(n):
            k = cond[i, 0, 0]
            if k == 0:
                rgb[i, :, 0, 0] = [c, x[i, 0, 0], 0]
            elif k == 1:
                rgb[i, :, 0, 0] = [x[i, 0, 0], c, 0]
            elif k == 2:
                rgb[i, :, 0, 0] = [0, c, x[i, 0, 0]]
            elif k == 3:
                rgb[i, :, 0, 0] = [0, x[i, 0, 0], c]
            elif k == 4:
                rgb[i, :, 0, 0] = [x[i, 0, 0], 0, c]
            else:
                rgb[i, :, 0, 0] = [c, 0, x[i, 0, 0]]

        rgb_tensor = torch.from_numpy(rgb).to(images.device)
        # Broadcast grayscale channel across 3 RGB channels and tint
        coloured = images.repeat(1, 3, 1, 1) * rgb_tensor
        return coloured

    def get_task_data(
        self,
        task_id: int,
        hue_angle: float,
        real_drift_pairs: dict[int, int] | None = None,
        is_train: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_set = self.raw_train if is_train else self.raw_test
        loader = DataLoader(base_set, batch_size=len(base_set), shuffle=False)
        imgs, targets = next(iter(loader))

        # 1. Apply Virtual Drift (Color palette shift)
        coloured_imgs = self._apply_hue_color(imgs, base_hue_deg=hue_angle)

        # 2. Apply Real Drift (Symmetric label permutations)
        targets_modified = targets.clone()
        if real_drift_pairs:
            for src_class, tgt_class in real_drift_pairs.items():
                mask = (targets == src_class)
                targets_modified[mask] = tgt_class

        return coloured_imgs, targets_modified

    def create_bagged_dataset(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        num_bags: int = 100,
        bag_size: int = 100,
        alpha: float = 0.3,
        seed: int = 42
    ) -> BaggedDataset:
        """
        Partitions instances into demographic bags governed by Dirichlet priors.
        """
        np.random.seed(seed)
        num_instances = num_bags * bag_size
        indices_by_class = {c: torch.where(labels == c)[0].numpy() for c in range(self.num_classes)}

        # Sample target bag priors Pi from Dirichlet
        target_priors = np.random.dirichlet([alpha] * self.num_classes, size=num_bags)
        
        bag_indices = []
        actual_priors = np.zeros((num_bags, self.num_classes), dtype=np.float32)

        for k in range(num_bags):
            # Compute required sample counts per class for bag k
            counts = np.random.multinomial(bag_size, target_priors[k])
            bag_k_idx = []
            for c in range(self.num_classes):
                if counts[c] > 0:
                    chosen = np.random.choice(indices_by_class[c], size=counts[c], replace=False)
                    bag_k_idx.extend(chosen)
            
            bag_indices.append(np.array(bag_k_idx, dtype=np.int64))
            # True empirical bag prior
            actual_priors[k] = np.bincount(labels[bag_k_idx].numpy(), minlength=self.num_classes) / bag_size

        flat_selected = np.concatenate(bag_indices)
        selected_imgs = images[flat_selected]
        selected_labels = labels[flat_selected]

        # Re-index bag references
        reindexed_bag_indices = []
        offset = 0
        for b_idx in bag_indices:
            sz = len(b_idx)
            reindexed_bag_indices.append(np.arange(offset, offset + sz, dtype=np.int64))
            offset += sz

        return BaggedDataset(
            data=selected_imgs,
            targets=selected_labels,
            bag_indices=reindexed_bag_indices,
            priors=torch.from_numpy(actual_priors).float()
        )