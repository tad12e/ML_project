"""From-scratch 1-hidden-layer MLP trained with Binary Cross-Entropy and backpropagation."""

from typing import List, Optional, Tuple

import numpy as np

from config import MLP_ACTIVATIONS


class MLPClassifier:
    """Input(n_features) -> Hidden(n_hidden, activation) -> Output(1, sigmoid)."""

    def __init__(
        self,
        n_hidden: int = 3,
        hidden_activation: str = "relu",
        lr: float = 0.5,
        epochs: int = 300,
        threshold: float = 0.5,
        seed: int = 42,
    ):
        if hidden_activation not in MLP_ACTIVATIONS:
            raise ValueError(f"Unsupported activation '{hidden_activation}'. Choose from {MLP_ACTIVATIONS}.")
        self.n_hidden = int(n_hidden)
        self.hidden_activation = hidden_activation
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.W1: Optional[np.ndarray] = None
        self.b1: Optional[np.ndarray] = None
        self.W2: Optional[np.ndarray] = None
        self.b2: Optional[np.ndarray] = None
        self.loss_history: List[float] = []
        self.diverged: bool = False

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

    def _hidden_forward(self, Z1: np.ndarray) -> np.ndarray:
        act = self.hidden_activation
        if act == "tanh":
            return np.tanh(Z1)
        if act == "sigmoid":
            return self._sigmoid(Z1)
        if act == "relu":
            return np.maximum(0.0, Z1)
        return np.where(Z1 >= 0.0, Z1, 0.01 * Z1)

    def _hidden_deriv(self, Z1: np.ndarray, A1: np.ndarray) -> np.ndarray:
        act = self.hidden_activation
        if act == "tanh":
            return 1.0 - A1 * A1
        if act == "sigmoid":
            return A1 * (1.0 - A1)
        if act == "relu":
            return (Z1 > 0.0).astype(np.float64)
        return np.where(Z1 >= 0.0, 1.0, 0.01)

    @staticmethod
    def _bce_loss(y_true: np.ndarray, y_hat: np.ndarray) -> float:
        y_c = np.clip(y_hat, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_true * np.log(y_c) + (1.0 - y_true) * np.log(1.0 - y_c)))

    def _init_params(self, n_features: int) -> None:
        rng = np.random.default_rng(self.seed)
        scale1 = np.sqrt(2.0 / n_features) if self.hidden_activation in ("relu", "leaky_relu") else np.sqrt(1.0 / n_features)
        scale2 = np.sqrt(1.0 / self.n_hidden)
        self.W1 = rng.normal(0.0, scale1, size=(n_features, self.n_hidden))
        self.b1 = np.zeros(self.n_hidden, dtype=np.float64)
        self.W2 = rng.normal(0.0, scale2, size=(self.n_hidden, 1))
        self.b2 = np.zeros(1, dtype=np.float64)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "MLPClassifier":
        X = np.asarray(X_train, dtype=np.float64)
        y_col = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
        n = float(X.shape[0])

        self._init_params(X.shape[1])
        self.loss_history = []
        self.diverged = False

        for _ in range(self.epochs):
            Z1 = X @ self.W1 + self.b1
            A1 = self._hidden_forward(Z1)
            A2 = self._sigmoid(A1 @ self.W2 + self.b2)
            loss = self._bce_loss(y_col, A2)

            if not np.isfinite(loss) or loss > 1e8:
                self.diverged = True
                break
            self.loss_history.append(loss)

            dZ2 = (A2 - y_col) / n
            dW2 = A1.T @ dZ2
            db2 = np.sum(dZ2, axis=0)
            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * self._hidden_deriv(Z1, A1)
            dW1 = X.T @ dZ1
            db1 = np.sum(dZ1, axis=0)

            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2

        return self

    def predict_and_proba(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        A1 = self._hidden_forward(X @ self.W1 + self.b1)
        probs = self._sigmoid(A1 @ self.W2 + self.b2).ravel()
        preds = (probs >= self.threshold).astype(np.int64)
        return preds, probs

    @property
    def trainable_params(self) -> int:
        if self.W1 is None:
            return 0
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)
