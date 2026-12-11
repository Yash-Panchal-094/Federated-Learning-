"""
model_common2.py
================
The prediction models. Every merging algorithm is compared with the SAME model,
so the model is chosen once (see MODEL below) and not changed between runs.

Input : rolling-window features of one node-minute (97 numbers with --features v2).
Output: probabilities for the 6 fault categories.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# the model used for all algorithm comparisons
MODEL = "mlp128d"


def build_model(name=None, n_features=97, n_classes=6, lr=1e-3):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    name = name or MODEL
    L = layers
    if name == "mlp64":                 # the model used so far (v3)
        m = models.Sequential([L.Input((n_features,)), L.Dense(64, activation="relu"),
                               L.Dense(32, activation="relu"), L.Dense(n_classes, activation="softmax")])
    elif name == "mlp128d":             # wider, with dropout
        m = models.Sequential([L.Input((n_features,)), L.Dense(128, activation="relu"), L.Dropout(0.2),
                               L.Dense(64, activation="relu"), L.Dropout(0.2), L.Dense(n_classes, activation="softmax")])
    elif name == "mlp96d":              # a little smaller, with dropout
        m = models.Sequential([L.Input((n_features,)), L.Dense(96, activation="relu"), L.Dropout(0.2),
                               L.Dense(48, activation="relu"), L.Dropout(0.2), L.Dense(n_classes, activation="softmax")])
    elif name == "res64":               # two residual blocks with layer normalisation
        inp = L.Input((n_features,))
        h = L.Dense(64)(inp)
        for _ in range(2):
            t = L.LayerNormalization()(h)
            t = L.Dense(64, activation="gelu")(t)
            t = L.Dropout(0.1)(t)
            t = L.Dense(64)(t)
            h = L.Add()([h, t])
        h = L.LayerNormalization()(h)
        m = models.Model(inp, L.Dense(n_classes, activation="softmax")(h))
    else:
        raise ValueError(name)
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy")
    return m
