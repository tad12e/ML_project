"""From-scratch single-layer (0-hidden-layer) feedforward classifier supporting 7 activations."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import FF_ACTIVATIONS

ACTIVATION_SPECS: Dict[str, Dict] = {
    "Step": {"supports_roc_auc": False, "loss_function": "Perceptron 0-1 Mistake Rate"},
    "Sigmoid": {"supports_roc_auc": True, "loss_function": "Binary Cross-Entropy (BCE)"},
    "Tanh": {"supports_roc_auc": True, "loss_function": "MSE on {-1, +1}"},
    "Linear": {"supports_roc_auc": True, "loss_function": "MSE on {-1, +1}"},
    "ReLU": {"supports_roc_auc": True, "loss_function": "MSE on {0, 1}"},
    "Leaky ReLU": {"supports_roc_auc": True, "loss_function": "MSE on {-1, +1}"},
    "Softsign": {"supports_roc_auc": True, "loss_function": "MSE on {-1, +1}"},
}


class SingleLayerFeedforward:
    """Single-unit classifier: Features -> z = X @ w + b -> Activation(z) -> Threshold."""

    def __init__(
        self,
        activation: str = "Sigmoid",
        lr: float = 0.1,
        epochs: int = 300,
        threshold: float = 0.5,
        seed: int = 42,
        leaky_alpha: float = 0.01,
    ):
        if activation not in FF_ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{activation}'. Choose from {FF_ACTIVATIONS}.")
        self.activation = activation
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.leaky_alpha = float(leaky_alpha)
        self.w: Optional[np.ndarray] = None
        self.b: float = 0.0
        self.loss_history: List[float] = []
        self.diverged: bool = False
        self.diverge_reason: Optional[str] = None

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z = X @ self.w + self.b
        act = self.activation
        if act == "Step":
            out = (z >= 0.0).astype(np.float64)
        elif act == "Sigmoid":
            out = 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))
        elif act == "Tanh":
            out = np.tanh(z)
        elif act == "Linear":
            out = z
        elif act == "ReLU":
            out = np.maximum(0.0, z)
        elif act == "Leaky ReLU":
            out = np.where(z >= 0.0, z, self.leaky_alpha * z)
        else:  # Softsign
            out = z / (1.0 + np.abs(z))
        return z, out

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "SingleLayerFeedforward":
        X = np.asarray(X_train, dtype=np.float64)
        y01 = np.asarray(y_train, dtype=np.float64)
        y_signed = 2.0 * y01 - 1.0
        n_samples, n_features = X.shape

        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(loc=0.0, scale=0.01, size=n_features)
        self.b = 0.0
        self.loss_history = []
        self.diverged = False
        self.diverge_reason = None

        act = self.activation
        for ep in range(1, self.epochs + 1):
            z, out = self.forward(X)
            if not np.isfinite(z).all() or not np.isfinite(out).all():
                self.diverged = True
                self.diverge_reason = f"Non-finite forward activation at epoch {ep}"
                break

            if act == "Step":
                err = y01 - out
                loss = float(np.mean(y01 != out))
                dw = -(X.T @ err) / float(n_samples)
                db = -float(np.mean(err))
            elif act == "Sigmoid":
                out_c = np.clip(out, 1e-12, 1.0 - 1e-12)
                loss = float(-np.mean(y01 * np.log(out_c) + (1.0 - y01) * np.log(1.0 - out_c)))
                dz = (out - y01) / float(n_samples)
                dw = X.T @ dz
                db = float(np.sum(dz))
            elif act == "Tanh":
                loss = float(np.mean((out - y_signed) ** 2))
                dz = (2.0 / float(n_samples)) * (out - y_signed) * (1.0 - out ** 2)
                dw = X.T @ dz
                db = float(np.sum(dz))
            elif act == "Linear":
                loss = float(np.mean((out - y_signed) ** 2))
                dz = (2.0 / float(n_samples)) * (out - y_signed)
                dw = X.T @ dz
                db = float(np.sum(dz))
            elif act == "ReLU":
                loss = float(np.mean((out - y01) ** 2))
                dz = (2.0 / float(n_samples)) * (out - y01) * (z > 0.0).astype(np.float64)
                dw = X.T @ dz
                db = float(np.sum(dz))
            elif act == "Leaky ReLU":
                loss = float(np.mean((out - y_signed) ** 2))
                d_act = np.where(z >= 0.0, 1.0, self.leaky_alpha)
                dz = (2.0 / float(n_samples)) * (out - y_signed) * d_act
                dw = X.T @ dz
                db = float(np.sum(dz))
            else:  # Softsign
                loss = float(np.mean((out - y_signed) ** 2))
                d_act = 1.0 / ((1.0 + np.abs(z)) ** 2)
                dz = (2.0 / float(n_samples)) * (out - y_signed) * d_act
                dw = X.T @ dz
                db = float(np.sum(dz))

            if (not np.isfinite(loss)) or loss > 1e8 or (not np.isfinite(dw).all()):
                self.diverged = True
                self.diverge_reason = f"Overflow/divergence at epoch {ep}"
                break

            self.loss_history.append(loss)
            self.w = self.w - self.lr * dw
            self.b = self.b - self.lr * db

            if (not np.isfinite(self.w).all()) or (not np.isfinite(self.b)) or np.linalg.norm(self.w) > 1e8:
                self.diverged = True
                self.diverge_reason = f"Weight explosion at epoch {ep}"
                break

        return self

    def predict_and_score(self, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.diverged:
            return np.zeros(len(X), dtype=np.int64), None
        z, out = self.forward(np.asarray(X, dtype=np.float64))
        if not np.isfinite(out).all():
            return np.zeros(len(X), dtype=np.int64), None
        if self.activation == "ReLU":
            preds = (out > 0.0).astype(np.int64)
        elif self.activation == "Sigmoid":
            preds = (out >= self.threshold).astype(np.int64)
        elif self.activation == "Step":
            preds = (z >= 0.0).astype(np.int64)
        else:
            preds = (out >= 0.0).astype(np.int64)
        score = out if ACTIVATION_SPECS[self.activation]["supports_roc_auc"] else None
        return preds, score
