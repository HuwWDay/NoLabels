"""
active_learning.py: Discrepancy-guided Voronoi partitioning and k-medoids prototype selection.
"""

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


def find_medoid(points: np.ndarray) -> int:
    """
    Returns the index (within points) of the medoid:
    the sample minimizing the sum of squared Euclidean distances to all other points.
    """
    dists = pairwise_distances(points, metric="sqeuclidean")
    return int(np.argmin(dists.sum(axis=1)))


class DriftGuidedActiveLearner:
    def __init__(self, num_spatial_cells: int = 25, drift_threshold: float = 0.05):
        self.num_spatial_cells = num_spatial_cells
        self.drift_threshold = drift_threshold

    def select_prototypes(
        self,
        images: torch.Tensor,             # Shape: (M, C, H, W)
        bag_indices: list[np.ndarray],    # Demographic bags
        true_source_priors: torch.Tensor, # Demographic priors Pi: (K, C)
        model: torch.nn.Module,           # Historical checkpoint f_{\theta_t}
        budget: int                       # Number of instance labels allowed
    ) -> list[int]:
        """
        Returns global instance indices to query for oracle labels.
        """
        device = next(model.parameters()).device
        model.eval()

        M = len(images)
        flat_feats = images.view(M, -1).cpu().numpy()

        # 1. Unsupervised spatial partitioning (Theorem 10)
        kmeans = KMeans(n_clusters=self.num_spatial_cells, random_state=42, n_init=5)
        cluster_assignments = kmeans.fit_predict(flat_feats)

        # 2. Get historical model posterior predictions
        with torch.no_grad():
            batch_size = 512
            probs_list = []
            for i in range(0, M, batch_size):
                bx = images[i:i + batch_size].to(device)
                probs = torch.softmax(model(bx), dim=1).cpu()
                probs_list.append(probs)
            pred_probs = torch.cat(probs_list, dim=0).numpy()

        K_src = len(bag_indices)
        num_classes = true_source_priors.shape[1]
        priors_np = true_source_priors.cpu().numpy()

        # 3. Compute Naive Bayes transport and discrepancy per spatial cell
        discrepancies = []
        cell_members = []

        for v in range(self.num_spatial_cells):
            v_idx = np.where(cluster_assignments == v)[0]
            cell_members.append(v_idx)
            if len(v_idx) == 0:
                discrepancies.append(0.0)
                continue

            # Model prediction in cell v
            pi_hat_v = pred_probs[v_idx].mean(axis=0)

            # Transported prior \hat{\pi}_v^{Bayes} = \sum_s w_{v,s} * \pi_s^{src}
            w_vs = np.zeros(K_src)
            for s, s_idx in enumerate(bag_indices):
                overlap = np.intersect1d(v_idx, s_idx)
                w_vs[s] = len(overlap) / len(v_idx)

            pi_bayes_v = w_vs @ priors_np

            # Discrepancy norm: || \hat{\pi}_{t,v} - \hat{\pi}_v^{Bayes} ||_2^2
            delta_v = np.sum((pi_hat_v - pi_bayes_v) ** 2)
            discrepancies.append(delta_v)

        discrepancies = np.array(discrepancies)

        # 4. Rank cells by drift signal
        drifting_cells = np.where(discrepancies >= self.drift_threshold)[0]
        if len(drifting_cells) == 0:
            # Fallback to top-discrepancy cells if threshold is not hit
            drifting_cells = np.argsort(discrepancies)[::-1]
        else:
            # Sort detected drifting cells by discrepancy magnitude
            drifting_cells = drifting_cells[np.argsort(discrepancies[drifting_cells])[::-1]]

        # 5. Extract medoid prototypes from prioritized cells
        queried_indices = []
        cell_cursor = 0
        while len(queried_indices) < budget and cell_cursor < len(drifting_cells):
            cell_id = drifting_cells[cell_cursor % len(drifting_cells)]
            members = cell_members[cell_id]

            # Filter out already queried points in this cell
            remaining = [idx for idx in members if idx not in queried_indices]
            if len(remaining) > 0:
                sub_feats = flat_feats[remaining]
                local_medoid = find_medoid(sub_feats)
                queried_indices.append(remaining[local_medoid])

            cell_cursor += 1

        # Fill any remainder with random choices if budget exceeds available clusters
        if len(queried_indices) < budget:
            pool = list(set(range(M)) - set(queried_indices))
            remainder = np.random.choice(pool, size=budget - len(queried_indices), replace=False)
            queried_indices.extend(remainder.tolist())

        return queried_indices[:budget]