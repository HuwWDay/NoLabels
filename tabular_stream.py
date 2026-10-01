"""
tabular_stream.py: Preprocessor and streaming pipeline for tabular concept drift datasets
(Electricity, Covertype, GasSensor) partitioned into Dirichlet-distributed weakly supervised bags.
"""

import os
import urllib.request
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from dataset import BaggedDataset


class TabularStream:
    """
    Manages loading, prequential windowing, and Dirichlet bagging for tabular drift benchmarks.
    """
    def __init__(self, dataset_name: str = "electricity", root: str = "./data_tabular"):
        self.dataset_name = dataset_name.lower()
        self.root = root
        os.makedirs(self.root, exist_ok=True)
        
        self.features, self.labels, self.num_classes = self._load_data()
        self.input_dim = self.features.shape[1]

    def _load_data(self) -> tuple[np.ndarray, np.ndarray, int]:
        """Loads and normalizes tabular stream data."""
        if self.dataset_name == "electricity":
            # Electricity (ELEC2): 45k instances, binary classification (0 or 1)
            csv_path = os.path.join(self.root, "electricity.csv")
            if not os.path.exists(csv_path):
                print("Downloading Electricity benchmark...")
                url = "https://raw.githubusercontent.com/scikit-multiflow/streaming-datasets/master/elecNormNew.csv"
                try:
                    urllib.request.urlretrieve(url, csv_path)
                except Exception:
                    # Fallback to OpenML format if raw URL is unreachable
                    from sklearn.datasets import fetch_openml
                    df_openml = fetch_openml("electricity", version=1, as_frame=True, parser="auto")
                    df = df_openml.frame
                    df.to_csv(csv_path, index=False)

            df = pd.read_csv(csv_path)
            # Identify target column (often 'class' or last column)
            target_col = df.columns[-1]
            y_raw = df[target_col].values
            
            # Map labels to consecutive integers 0..C-1
            classes, y_int = np.unique(y_raw, return_inverse=True)
            X_raw = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).values

            # Normalize numerical features
            scaler = StandardScaler()
            X_norm = scaler.fit_transform(X_raw).astype(np.float32)
            return X_norm, y_int.astype(np.int64), len(classes)

        elif self.dataset_name == "covertype":
            # Covertype: 581k instances, 7 classes
            from sklearn.datasets import fetch_covtype
            data = fetch_covtype(data_home=self.root)
            scaler = StandardScaler()
            X_norm = scaler.fit_transform(data.data[:50000]).astype(np.float32) # Subsample stream for quick execution
            y_int = (data.target[:50000] - 1).astype(np.int64) # 1-indexed to 0-indexed
            return X_norm, y_int, 7

        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")

    def get_stream_task(
        self,
        task_id: int,
        window_size: int = 4000,
        train_ratio: float = 0.75
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Slices streaming window into consecutive time phases.
        """
        start_idx = task_id * window_size
        end_idx = start_idx + window_size

        if end_idx > len(self.features):
            raise IndexError(f"Task index {task_id} exceeds dataset length.")

        X_win = self.features[start_idx:end_idx]
        y_win = self.labels[start_idx:end_idx]

        split = int(window_size * train_ratio)
        train_x, test_x = torch.from_numpy(X_win[:split]), torch.from_numpy(X_win[split:])
        train_y, test_y = torch.from_numpy(y_win[:split]), torch.from_numpy(y_win[split:])

        return train_x, train_y, test_x, test_y

    def create_bagged_dataset(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        num_bags: int = 20,
        alpha: float = 0.5,
        seed: int = 42
    ) -> BaggedDataset:
        """
        Partitions the task window into non-uniform weakly supervised demographic bags[cite: 8].
        """
        np.random.seed(seed)
        n_samples = len(features)
        bag_size = n_samples // num_bags

        # Sample Dirichlet priors for target bags[cite: 8]
        target_priors = np.random.dirichlet([alpha] * self.num_classes, size=num_bags)
        indices_by_class = {c: torch.where(labels == c)[0].numpy() for c in range(self.num_classes)}

        bag_indices = []
        actual_priors = np.zeros((num_bags, self.num_classes), dtype=np.float32)

        # Distribute instances matching Dirichlet proportions as closely as possible[cite: 8]
        for k in range(num_bags):
            counts = np.random.multinomial(bag_size, target_priors[k])
            bag_k_idx = []
            for c in range(self.num_classes):
                avail = len(indices_by_class[c])
                take = min(counts[c], avail)
                if take > 0:
                    chosen = np.random.choice(indices_by_class[c], size=take, replace=False)
                    bag_k_idx.extend(chosen)
                    indices_by_class[c] = np.setdiff1d(indices_by_class[c], chosen)

            # If class counts ran short, fill remainder uniformly
            if len(bag_k_idx) < bag_size:
                rem_pool = np.concatenate(list(indices_by_class.values()))
                shortfall = bag_size - len(bag_k_idx)
                if len(rem_pool) >= shortfall:
                    fill = np.random.choice(rem_pool, size=shortfall, replace=False)
                    bag_k_idx.extend(fill)
                    for c in range(self.num_classes):
                        indices_by_class[c] = np.setdiff1d(indices_by_class[c], fill)

            bag_indices.append(np.array(bag_k_idx, dtype=np.int64))
            actual_priors[k] = np.bincount(labels[bag_k_idx].numpy(), minlength=self.num_classes) / len(bag_k_idx)

        flat_selected = np.concatenate(bag_indices)
        selected_x = features[flat_selected]
        selected_y = labels[flat_selected]

        reindexed_bag_indices = []
        offset = 0
        for b_idx in bag_indices:
            sz = len(b_idx)
            reindexed_bag_indices.append(np.arange(offset, offset + sz, dtype=np.int64))
            offset += sz

        return BaggedDataset(
            data=selected_x,
            targets=selected_y,
            bag_indices=reindexed_bag_indices,
            priors=torch.from_numpy(actual_priors).float()
        )