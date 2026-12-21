"""Temporal-preserving CryCare-DSCNN-v2 and baseline models (SPEC section 4.2)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[2] / "ai_output" / ".keras"))

import numpy as np
import tensorflow as tf

# Required TF 2.15 + TFMOT 0.8.0 LazyLoader initialization
_ = tf.keras.Model
_ = tf.compat.v1.keras.Model
_ = tf.compat.v2.keras.Model

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, regularizers


def build_crycare_dscnn_v2(
    input_shape: Tuple[int, int, int] = (40, 201, 1),
    l2_weight: float = 1e-4,
    name: str = "CryCare_DSCNN_v2",
) -> tf.keras.Model:
    """
    Build Temporal-Preserving Depthwise-Separable CNN (CryCare-DSCNN-v2).
    Scaled to 24/40/64/80 channels (~23K params, ~42 KB INT8 < 80 KB limit),
    retaining ~26 temporal frames (~77 ms/frame) before GlobalAveragePooling2D
    and using standard tf.keras.layers.ReLU() for clean TFMOT 0.8.0 QAT.
    """
    reg = regularizers.l2(l2_weight) if l2_weight and l2_weight > 0 else None
    inputs = tf.keras.Input(shape=input_shape, name="mel_input")

    # Stem: (40, 201, 1) -> (20, 101, 24)
    x = layers.Conv2D(
        24,
        (3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="stem_conv",
    )(inputs)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    # DS-Block 1: (20, 101, 24) -> (10, 51, 40)
    x = layers.DepthwiseConv2D(
        (3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        name="ds1_dw",
    )(x)
    x = layers.BatchNormalization(name="ds1_dw_bn")(x)
    x = layers.ReLU(name="ds1_dw_relu")(x)
    x = layers.Conv2D(
        40,
        (1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="ds1_pw",
    )(x)
    x = layers.BatchNormalization(name="ds1_pw_bn")(x)
    x = layers.ReLU(name="ds1_pw_relu")(x)

    # DS-Block 2: (10, 51, 40) -> (5, 26, 64)
    x = layers.DepthwiseConv2D(
        (3, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        name="ds2_dw",
    )(x)
    x = layers.BatchNormalization(name="ds2_dw_bn")(x)
    x = layers.ReLU(name="ds2_dw_relu")(x)
    x = layers.Conv2D(
        64,
        (1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="ds2_pw",
    )(x)
    x = layers.BatchNormalization(name="ds2_pw_bn")(x)
    x = layers.ReLU(name="ds2_pw_relu")(x)

    # DS-Block 3 (freq-only downsample): (5, 26, 64) -> (3, 26, 80)
    x = layers.DepthwiseConv2D(
        (3, 3),
        strides=(2, 1),
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        name="ds3_dw",
    )(x)
    x = layers.BatchNormalization(name="ds3_dw_bn")(x)
    x = layers.ReLU(name="ds3_dw_relu")(x)
    x = layers.Conv2D(
        80,
        (1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="ds3_pw",
    )(x)
    x = layers.BatchNormalization(name="ds3_pw_bn")(x)
    x = layers.ReLU(name="ds3_pw_relu")(x)

    # Temporal Context Block: (3, 26, 80) -> (3, 26, 80)
    x = layers.DepthwiseConv2D(
        (1, 5),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        name="tctx_dw",
    )(x)
    x = layers.BatchNormalization(name="tctx_dw_bn")(x)
    x = layers.ReLU(name="tctx_dw_relu")(x)
    x = layers.Conv2D(
        80,
        (1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="tctx_pw",
    )(x)
    x = layers.BatchNormalization(name="tctx_pw_bn")(x)
    x = layers.ReLU(name="tctx_pw_relu")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.30, name="drop1")(x)
    x = layers.Dense(32, kernel_regularizer=reg, name="fc1")(x)
    x = layers.ReLU(name="fc1_relu")(x)
    x = layers.Dropout(0.20, name="drop2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prob_cry")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


def build_pooled_mel_features(X_mel: np.ndarray) -> np.ndarray:
    """
    Collapse temporal axis into per-Mel-bin mean and std (80 features) for the
    lightweight baseline, demonstrating why temporal preservation matters.
    Expects shape (N, 40, 201) or (N, 40, 201, 1).
    """
    arr = X_mel[..., 0] if X_mel.ndim == 4 else X_mel
    mean_feats = np.mean(arr, axis=2)
    std_feats = np.std(arr, axis=2)
    return np.concatenate([mean_feats, std_feats], axis=1).astype(np.float32)


class LightweightTemporalPooledBaseline:
    """Standardized Logistic Regression on temporally pooled Mel statistics (80 dims)."""

    def __init__(self, c: float = 1.0, max_iter: int = 1000, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=c,
            max_iter=max_iter,
            class_weight="balanced",
            random_state=random_state,
        )

    def fit(self, X_mel_train: np.ndarray, y_train: np.ndarray) -> "LightweightTemporalPooledBaseline":
        feats = build_pooled_mel_features(X_mel_train)
        feats_scaled = self.scaler.fit_transform(feats)
        self.clf.fit(feats_scaled, y_train)
        return self

    def predict_proba(self, X_mel: np.ndarray) -> np.ndarray:
        feats = build_pooled_mel_features(X_mel)
        feats_scaled = self.scaler.transform(feats)
        return self.clf.predict_proba(feats_scaled)[:, 1].astype(np.float32)


class NaiveMajorityBaseline:
    """Predicts the training majority class and constant prior probability."""

    def __init__(self) -> None:
        self.prior: float = 0.5
        self.majority_class: int = 1

    def fit(self, y_train: np.ndarray) -> "NaiveMajorityBaseline":
        pos_rate = float(np.mean(y_train))
        self.prior = pos_rate
        self.majority_class = 1 if pos_rate >= 0.5 else 0
        return self

    def predict_proba(self, n_samples: int) -> np.ndarray:
        return np.full(n_samples, self.prior, dtype=np.float32)
