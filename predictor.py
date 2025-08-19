# submission.py
# ---------------------------------------------
# AlphaNova August 2025 — TensorFlow Submission
# Single shared NN with a personalized first layer
# ---------------------------------------------
import os
import warnings
from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =========================================================
#                      BASE PREDICTOR
# (kept here so the file is self-contained as requested)
# =========================================================
class Predictor(ABC):
    """Base class for all predictors in the competition."""

    @abstractmethod
    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        """Train the predictor on the given data.

        Args:
            features: Feature values (MultiIndex columns: (feature, ticker))
            target: Target returns (columns: tickers; rows aligned with features)
        """
        pass

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Make predictions on the given data.

        Args:
            features: Feature values (MultiIndex columns: (feature, ticker))

        Returns:
            DataFrame with predictions, same shape/columns as target returns
            (cross-sectionally z-scored per timestamp).
        """
        pass


# =========================================================
#                    UTILS & PREPROCESSING
# =========================================================
def set_global_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def safe_zscore_rows(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Cross-sectional z-score per row (timestamp).
    Enforces mean 0 and variance 1 across assets within each sample.
    """
    mean = matrix.mean(axis=1, keepdims=True)
    var = matrix.var(axis=1, keepdims=True)
    std = np.sqrt(np.maximum(var, eps))
    z = (matrix - mean) / std
    z = np.where(np.isfinite(z), z, 0.0)  # robustify
    return z


def _check_features_multiindex(features: pd.DataFrame) -> None:
    if not isinstance(features.columns, pd.MultiIndex) or features.columns.nlevels != 2:
        raise ValueError(
            "Features must have a 2-level MultiIndex columns: (feature_name, ticker)."
        )


def reorder_feature_columns(features: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Ensure a consistent MultiIndex column order: first by feature name, then by ticker (both sorted).
    Returns reordered features, ordered feature_names, ordered ticker_names.
    """
    _check_features_multiindex(features)

    feature_names = sorted(features.columns.get_level_values(0).unique().tolist())
    ticker_names = sorted(features.columns.get_level_values(1).unique().tolist())

    ordered_columns = pd.MultiIndex.from_product([feature_names, ticker_names])
    missing = set(ordered_columns) - set(features.columns)
    if missing:
        raise ValueError(
            f"Features are missing expected columns (first 10 shown): {sorted(list(missing))[:10]}"
        )

    features_ordered = features[ordered_columns]
    return features_ordered, feature_names, ticker_names


def features_to_flat_X(
    features: pd.DataFrame,
    wanted_feature_order: List[str],
    wanted_ticker_order: List[str],
) -> np.ndarray:
    """
    Convert a MultiIndex (feature, ticker) DataFrame into a flattened (N, A*F) numpy array
    with deterministic ordering: **grouped by asset** so that for asset j, its 41 features
    are contiguous in the flat vector.

    Ordering used in the flat vector:
        blocks of (feature_1..feature_F) for ticker_1,
        then blocks for ticker_2, etc.

    Args:
        features: DataFrame with (feature, ticker) MultiIndex columns.
        wanted_feature_order: list of feature names in the desired order.
        wanted_ticker_order: list of ticker names in the desired order.

    Returns:
        X: np.ndarray of shape (N, A*F)
    """
    _check_features_multiindex(features)
    ordered_columns = pd.MultiIndex.from_product([wanted_feature_order, wanted_ticker_order])
    feats = features[ordered_columns].to_numpy()  # shape (N, F*A) in (feature, ticker) order

    N = feats.shape[0]
    F = len(wanted_feature_order)
    A = len(wanted_ticker_order)

    # reshape (N, F*A) -> (N, F, A) -> transpose to (N, A, F) -> flatten to (N, A*F)
    feats = feats.reshape(N, F, A).transpose(0, 2, 1).reshape(N, A * F)
    return feats


# =========================================================
#            CUSTOM LAYER: PERSONALIZED FIRST LAYER
# =========================================================
class PersonalizedPerAssetDot(layers.Layer):
    """
    Personalized first layer:
      Input  shape: (batch, A*F) where A=num_assets, F=num_features
      Internally reshaped to (batch, A, F). For each asset j, compute:
          y_j = X_j · W_j + b_j
      No sharing across assets in this layer.
      Output shape: (batch, A)
    """

    def __init__(self, num_assets: int, num_features: int, use_bias: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.num_assets = num_assets
        self.num_features = num_features
        self.use_bias = use_bias

    def build(self, input_shape):
        self.W = self.add_weight(
            name="W",
            shape=(self.num_assets, self.num_features),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = (
            self.add_weight(
                name="b",
                shape=(self.num_assets,),
                initializer="zeros",
                trainable=True,
            )
            if self.use_bias
            else None
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs: (batch, A*F) -> reshape to (batch, A, F)
        x = tf.reshape(inputs, (-1, self.num_assets, self.num_features))
        # (batch, A, F) * (A, F) -> (batch, A) via elementwise product + sum over features
        y = tf.reduce_sum(x * tf.expand_dims(self.W, axis=0), axis=-1)  # (batch, A)
        if self.b is not None:
            y = y + self.b
        return y

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "num_assets": self.num_assets,
                "num_features": self.num_features,
                "use_bias": self.use_bias,
            }
        )
        return cfg


def build_model(num_assets: int = 20, num_features: int = 41, hidden_dim: int = 64, dropout: float = 0.0) -> keras.Model:
    """
    Build the shared personalized model.

    Pipeline:
      Input (A*F) -> PersonalizedPerAssetDot -> Dense(hidden_dim) -> GELU -> [Dropout] -> Dense(A) -> zscore
    """
    inp = keras.Input(shape=(num_assets * num_features,), name="features_flat")

    x = PersonalizedPerAssetDot(num_assets=num_assets, num_features=num_features, name="personalized_dot")(inp)
    x = layers.Dense(hidden_dim, name="mix_dense_1")(x)
    x = layers.Activation("gelu", name="gelu_1")(x)
    if dropout and dropout > 0:
        x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(num_assets, name="mix_dense_out")(x)

    # Cross-sectional zscore per sample (across assets)
    def zscore_layer(t):
        mean = tf.reduce_mean(t, axis=-1, keepdims=True)
        var = tf.math.reduce_variance(t, axis=-1, keepdims=True)
        std = tf.sqrt(var + 1e-8)
        return (t - mean) / std

    out = layers.Lambda(zscore_layer, name="zscore")(x)
    model = keras.Model(inputs=inp, outputs=out, name="shared_personalized_alpha_model")
    return model


# =========================================================
#                     SUBMISSION PREDICTOR
# =========================================================
class TensorFlowPredictor(Predictor):
    """
    TensorFlow-based Predictor for the competition.

    - Trains a single shared model that outputs a 20-dim vector per sample.
    - Inputs are flattened per-sample vectors of length (num_assets * num_features).
    - Predictions are z-scored per sample to respect contest constraints.
    """
    def __init__(
        self,
        num_assets: int = 20,
        num_features: int = 41,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        epochs: int = 30,
        batch_size: int = 128,
        seed: int = 42,
        verbose: int = 0,
        learning_rate: float = 1e-3,
    ):
        super().__init__()
        self.num_assets = num_assets
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.verbose = verbose
        self.learning_rate = learning_rate

        set_global_seed(self.seed)
        self.model = build_model(num_assets, num_features, hidden_dim, dropout)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")

        # Will be filled during training
        self._ticker_order: List[str] = []
        self._feature_order: List[str] = []

    # ------------------------------
    # INTERNAL SHAPING
    # ------------------------------
    def _prepare_X(
        self,
        features: pd.DataFrame,
    ) -> np.ndarray:
        """
        Convert features DF to (N, A*F) using stored orders.
        If no stored order (first call), infer and lock them.
        """
        feats_ordered, feats_names, tickers = reorder_feature_columns(features)

        if not self._feature_order:
            self._feature_order = feats_names
        if not self._ticker_order:
            self._ticker_order = tickers

        return features_to_flat_X(features, self._feature_order, self._ticker_order)

    # ------------------------------
    # API: TRAIN
    # ------------------------------
    def train(self, features: pd.DataFrame, target: pd.DataFrame) -> None:
        """
        Train the model.
        Args:
            features: MultiIndex columns (feature, ticker), index aligned with target
            target:   columns are ticker names (20 columns), z-scored per timestamp by organizer
        """
        if not isinstance(target, pd.DataFrame):
            raise ValueError("target must be a pandas DataFrame")

        # Lock ticker order to target columns order (contest evaluator expects this)
        self._ticker_order = list(target.columns)

        X = self._prepare_X(features)   # (N, A*F)
        y = target.to_numpy()           # (N, A)

        # Safety: dimensionality checks
        A = self.num_assets
        F = self.num_features
        if X.shape[1] != A * F:
            raise ValueError(f"Expected flat features of size {A*F}, got {X.shape[1]}. Check feature/ticker counts.")
        if y.shape[1] != A:
            raise ValueError(f"Expected target columns {A}, got {y.shape[1]}.")

        # Callbacks (simple early stopping on training loss; official split remains with organizer)
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
        ]

        self.model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=self.verbose,
            callbacks=callbacks,
        )

    # ------------------------------
    # API: PREDICT
    # ------------------------------
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predict cross-sectional z-scored signals.
        Returns a DataFrame (index=features.index, columns=tickers in training/target order).
        """
        if not self._ticker_order:
            # Fall back to inferred order if train wasn't called (not expected in contest)
            _, _, tickers = reorder_feature_columns(features)
            self._ticker_order = tickers

        X = self._prepare_X(features)  # (N, A*F)
        pred = self.model.predict(X, batch_size=self.batch_size, verbose=self.verbose)  # (N, A)

        # Enforce exact z-scoring per row again (model already does it, this is a hard guard).
        pred = safe_zscore_rows(pred)

        out = pd.DataFrame(pred, index=features.index, columns=self._ticker_order)
        out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out


# =========================================================
#           OPTIONAL: SMOKE TEST WHEN RUN DIRECTLY
#   (kept lightweight; the official runner loads data)
# =========================================================
if __name__ == "__main__":
    print("submission.py: TensorFlowPredictor is ready.")

    # Tiny smoke-test with synthetic shapes only (no real training).
    A, F = 20, 41
    N = 8
    idx = pd.RangeIndex(N, name="time")
    feats = [f"f{k}" for k in range(1, F + 1)]
    ticks = [f"T{k:02d}" for k in range(1, A + 1)]

    cols = pd.MultiIndex.from_product([feats, ticks], names=["feature", "ticker"])
    X_df = pd.DataFrame(np.random.randn(N, A * F), index=idx, columns=cols)
    Y_df = pd.DataFrame(np.random.randn(N, A), index=idx, columns=ticks)

    model = TensorFlowPredictor(epochs=1, verbose=0)  # quick smoke
    model.train(X_df, Y_df)
    Y_pred = model.predict(X_df)

    print("Pred shape:", Y_pred.shape)
    print("Per-row means (≈0):", np.round(Y_pred.mean(1).values[:3], 6))
    print("Per-row vars  (≈1):", np.round(Y_pred.var(1).values[:3], 6))
