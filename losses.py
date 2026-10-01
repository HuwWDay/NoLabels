"""
losses.py: Implementations of Proportion-matching (L_prop) and
Surrogate-Set Classification (L_UL) objectives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BagProportionLoss(nn.Module):
    """
    Direct Bag-Level Proportion Matching Loss (L_prop).
    Minimizes the Mean KL divergence between true bag priors and aggregated model posteriors.
    """
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        predicted_probs: torch.Tensor,    # Shape: (B, C)
        bag_indices: torch.Tensor,        # Shape: (B,)
        ground_truth_priors: torch.Tensor # Shape: (K, C)
    ) -> torch.Tensor:
        device = predicted_probs.device
        num_bags, num_classes = ground_truth_priors.shape

        # Ensure ground truth priors reside on the compute device
        if ground_truth_priors.device != device:
            ground_truth_priors = ground_truth_priors.to(device)

        # Compute empirical predicted bag distributions: \hat{\pi}_k
        bag_indices_expanded = bag_indices.unsqueeze(1).expand(-1, num_classes)
        bag_sums = torch.zeros(num_bags, num_classes, device=device)
        bag_sums.scatter_add_(0, bag_indices_expanded, predicted_probs)

        # Count occurrences per bag in the current mini-batch
        bag_counts = torch.zeros(num_bags, 1, device=device)
        bag_counts.scatter_add_(
            0,
            bag_indices.unsqueeze(1),
            torch.ones_like(bag_indices.unsqueeze(1), dtype=torch.float32)
        )

        # Mask active bags present in this batch
        active_mask = (bag_counts.squeeze(1) > 0)
        bag_probs = bag_sums[active_mask] / (bag_counts[active_mask] + self.eps)
        true_priors = ground_truth_priors[active_mask]

        # D_KL(\pi_k || \hat{\pi}_k) = \sum \pi_k * log(\pi_k / \hat{\pi}_k)
        true_priors = torch.clamp(true_priors, min=self.eps)
        bag_probs = torch.clamp(bag_probs, min=self.eps)

        kl_div = torch.sum(true_priors * (torch.log(true_priors) - torch.log(bag_probs)), dim=1)
        return torch.mean(kl_div)


class SurrogateSetClassificationLoss(nn.Module):
    """
    Instance-Level Surrogate-Set Classification Loss (L_UL).
    Uses known bag mixture proportions Q_t to formulate instance-to-bag classification.
    """
    def __init__(self, priors: torch.Tensor, eps: float = 1e-7):
        super().__init__()
        self.eps = eps
        
        device = priors.device
        dtype = priors.dtype
        num_bags, num_classes = priors.shape

        # Uniform bag distribution P(Z) on the same device and dtype
        p_z = torch.ones(num_bags, device=device, dtype=dtype) / num_bags
        
        # Marginal class prior P(Y)
        p_y = priors.T @ p_z  # Shape: (C,)

        # Construct transition matrix Q_t where Q_t[k, c] = P(Z=k | Y=c)
        q_matrix = torch.zeros(num_bags, num_classes, device=device, dtype=dtype)
        for c in range(num_classes):
            if p_y[c] > 0:
                q_matrix[:, c] = (priors[:, c] * p_z) / p_y[c]

        self.register_buffer("Q", q_matrix)  # Shape: (K, C)

    def forward(
        self,
        predicted_probs: torch.Tensor, # Shape: (B, C)
        bag_targets: torch.Tensor      # Shape: (B,)
    ) -> torch.Tensor:
        # P_theta(Z=k | x) = \sum_c Q[k, c] * P_theta(Y=c | x)
        prob_bag_assignment = torch.matmul(predicted_probs, self.Q.T)
        prob_bag_assignment = torch.clamp(prob_bag_assignment, min=self.eps)

        # Negative log-likelihood of observing true bag surrogate labels
        nll = -torch.log(prob_bag_assignment.gather(1, bag_targets.unsqueeze(1)).squeeze(1))
        return torch.mean(nll)