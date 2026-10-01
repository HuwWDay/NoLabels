"""
models.py: Continual learning backbone and knowledge distillation wrapper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinualMLP(nn.Module):
    """
    Multi-Layer Perceptron (2 hidden layers) with Batch Normalization
    and ReLU activations as specified in Section 4.1.
    """
    def __init__(self, input_dim: int = 3 * 28 * 28, hidden_dim1: int = 256, hidden_dim2: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim1),
            nn.BatchNorm1d(hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.BatchNorm1d(hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return F.softmax(logits, dim=1)


class ContinualWrapper(nn.Module):
    """
    Coordinates current model, frozen teacher model for Temporal KD,
    and handles forward evaluation.
    """
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.teacher: nn.Module | None = None

    def freeze_teacher(self):
        import copy
        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def compute_kd_loss(self, x: torch.Tensor, tau: float = 2.0) -> torch.Tensor:
        if self.teacher is None:
            return torch.tensor(0.0, device=x.device)
        with torch.no_grad():
            teacher_logits = self.teacher(x)
            teacher_soft = F.softmax(teacher_logits / tau, dim=1)
        student_logits = self.backbone(x)
        student_log_soft = F.log_softmax(student_logits / tau, dim=1)
        
        # Soft KL distillation
        kl = F.kl_div(student_log_soft, teacher_soft, reduction='batchmean')
        return (tau ** 2) * kl