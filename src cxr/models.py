"""
Model definitions for cross-population CXR experiments.

Architecture: DenseNet-121 (Huang et al., 2017) pretrained on ImageNet.
  - Final classifier: 1024 → 1 (binary sigmoid)
  - Dropout for MC Dropout uncertainty estimation
  - Knowledge distillation: teacher-student framework (Hinton et al., 2015)
  - Temperature scaling: post-hoc calibration (Guo et al., 2017)
"""

__all__ = ["CXRClassifier", "DistillationLoss", "TemperatureScaler", "mc_dropout_predict", "mc_dropout_mode", "create_teacher_student"]


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, Tuple
from contextlib import contextmanager
from logging_config import get_logger

logger = get_logger()


# ─────────────────────────────────────────────────────────────
#  DenseNet-121 Binary Classifier
# ─────────────────────────────────────────────────────────────

class CXRClassifier(nn.Module):
    """
    DenseNet-121 binary classifier for chest X-ray normal/abnormal.

    Returns raw logits (pre-sigmoid). Apply sigmoid for probabilities
    or use BCEWithLogitsLoss which is numerically more stable.
    """

    def __init__(self, pretrained: bool = True, dropout_rate: float = 0.2):
        super().__init__()
        if pretrained:
            weights = models.DenseNet121_Weights.IMAGENET1K_V1
            self.backbone = models.densenet121(weights=weights)
        else:
            self.backbone = models.densenet121(weights=None)

        num_features = self.backbone.classifier.in_features  # 1024
        self.backbone.classifier = nn.Identity()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(num_features, 1)

        # Proper initialisation for the new FC layer
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: backbone → dropout → FC → raw logit (pre-sigmoid)."""
        features = self.backbone(x)
        features = self.dropout(features)
        logits = self.fc(features)
        return logits.squeeze(-1)

    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities from raw logits."""
        return torch.sigmoid(self.forward(x))

    def freeze_backbone(self, num_blocks: int = 0) -> None:
        """Freeze first N DenseBlocks + initial conv for fine-tuning."""
        if num_blocks == 0:
            return

        for param in self.backbone.features.conv0.parameters():
            param.requires_grad = False
        for param in self.backbone.features.norm0.parameters():
            param.requires_grad = False

        for i in range(1, num_blocks + 1):
            for name in [f"denseblock{i}", f"transition{i}"]:
                layer = getattr(self.backbone.features, name, None)
                if layer is not None:
                    for param in layer.parameters():
                        param.requires_grad = False

        frozen = sum(1 for p in self.parameters() if not p.requires_grad)
        total = sum(1 for p in self.parameters())
        logger.info(f"  Frozen {frozen}/{total} parameter groups")

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True


# ─────────────────────────────────────────────────────────────
#  Monte Carlo Dropout (safe implementation)
# ─────────────────────────────────────────────────────────────

@contextmanager
def mc_dropout_mode(model: nn.Module) -> None:
    """
    Context manager that enables dropout during inference
    WITHOUT side-effecting the model's training state.
    """
    was_training = model.training
    # Enable dropout layers only
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    try:
        yield
    finally:
        # Restore original state
        if not was_training:
            model.eval()


def mc_dropout_predict(model: CXRClassifier,
                       x: torch.Tensor,
                       n_iterations: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Monte Carlo Dropout prediction for epistemic uncertainty.

    Uses context manager to safely enable dropout without
    corrupting the model's eval state.

    Returns:
        mean_probs: Mean probability across MC samples (B,)
        epistemic_uncertainty: Std dev across MC samples (B,)
    """
    model.eval()
    predictions = []

    with mc_dropout_mode(model):
        with torch.no_grad():
            for _ in range(n_iterations):
                logits = model(x)
                probs = torch.sigmoid(logits)
                predictions.append(probs)

    predictions = torch.stack(predictions, dim=0)  # (n_iter, B)
    mean_probs = predictions.mean(dim=0)
    epistemic_uncertainty = predictions.std(dim=0)

    return mean_probs, epistemic_uncertainty


# ─────────────────────────────────────────────────────────────
#  Knowledge Distillation
# ─────────────────────────────────────────────────────────────

class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss (Hinton et al., 2015).

    L = alpha * L_KD(soft_student, soft_teacher) + (1-alpha) * L_BCE(student, hard_label)

    Temperature-scaled sigmoid for binary classification:
      soft_prob = sigmoid(logit / T)

    The T^2 scaling factor compensates for the reduced gradient magnitude
    caused by the flatter softmax at higher temperatures.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(self,
                student_logits: torch.Tensor,
                teacher_logits: torch.Tensor,
                hard_labels: torch.Tensor) -> torch.Tensor:
        """Compute combined KD + BCE loss with T² gradient scaling."""
        # Teacher logits must be detached (no gradient flow to teacher)
        teacher_logits = teacher_logits.detach()

        # Temperature-scaled soft targets
        soft_teacher = torch.sigmoid(teacher_logits / self.temperature)
        soft_student_logits = student_logits / self.temperature

        # KD loss: BCE between soft student and soft teacher
        kd_loss = F.binary_cross_entropy_with_logits(
            soft_student_logits, soft_teacher
        ) * (self.temperature ** 2)

        # Hard label loss
        hard_loss = F.binary_cross_entropy_with_logits(
            student_logits, hard_labels.float()
        )

        return self.alpha * kd_loss + (1 - self.alpha) * hard_loss


def create_teacher_student(teacher_checkpoint: str,
                           device: str = "cuda",
                           pretrained_student: bool = True
                           ) -> Tuple[CXRClassifier, CXRClassifier]:
    """
    Create frozen teacher from checkpoint and trainable student.
    """
    teacher = CXRClassifier(pretrained=False)
    state_dict = torch.load(teacher_checkpoint, map_location=device, weights_only=True)
    teacher.load_state_dict(state_dict)
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    student = CXRClassifier(pretrained=pretrained_student)
    student.to(device)

    return teacher, student


# ─────────────────────────────────────────────────────────────
#  Temperature Scaling (post-hoc calibration)
# ─────────────────────────────────────────────────────────────

class TemperatureScaler(nn.Module):
    """
    Learned temperature scaling for post-hoc calibration (Guo et al., 2017).

    Fits a single scalar T on validation logits to minimise NLL.
    Calibrated probability = sigmoid(logit / T).

    Temperature is CLAMPED to [min_T, max_T] to prevent:
      - T → 0: sigmoid saturates, probabilities collapse to 0/1
      - T → ∞: all probabilities collapse to 0.5
      - T < 0: probability ordering inverts (catastrophic)
    """

    def __init__(self, min_temperature: float = 0.1,
                 max_temperature: float = 10.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling: logits / clamp(T, min, max)."""
        T = torch.clamp(self.temperature, self.min_temperature, self.max_temperature)
        return logits / T

    def fit(self, logits: torch.Tensor, labels: torch.Tensor,
            max_iter: int = 100, lr: float = 0.01) -> None:
        """Fit temperature on validation logits via LBFGS."""
        self.train()
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def closure():
            """LBFGS closure: zero_grad → forward → loss → backward."""
            optimizer.zero_grad()
            scaled = self.forward(logits)
            loss = criterion(scaled, labels.float())
            loss.backward()
            return loss

        optimizer.step(closure)
        self.eval()

        T_val = torch.clamp(
            self.temperature, self.min_temperature, self.max_temperature
        ).item()
        logger.info(f"  Learned temperature: {T_val:.4f}")

    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """Return calibrated probabilities: sigmoid(logit / T)."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(logits))
