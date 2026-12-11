"""
local_train.py
==============
Training and testing steps that run on a client. Used by run_client_v4.py (the Pis)
and by sim_fl.py (the laptop simulation), so both do exactly the same thing.
"""
import time
import numpy as np


def make_step(model, prox=False, label_smoothing=0.0, gamma=0.0, n_classes=6):
    """One learning step on a batch. Optional extras:
       prox            FedProx penalty 0.5*mu*||w - w_shared||^2
       label_smoothing soften the 0/1 answers a little (less overconfidence)
       gamma           focal loss: down-weight easy examples (0 = off)"""
    import tensorflow as tf
    eps = 1e-7

    @tf.function
    def step(x, y, sw, ref, mu):
        with tf.GradientTape() as tape:
            p = model(x, training=True)
            p = tf.clip_by_value(p, eps, 1.0)
            oh = tf.one_hot(y, n_classes)
            if label_smoothing > 0:
                oh = oh * (1.0 - label_smoothing) + label_smoothing / n_classes
            ce = -tf.reduce_sum(oh * tf.math.log(p), axis=1)
            if gamma > 0:
                pt = tf.reduce_sum(tf.one_hot(y, n_classes) * p, axis=1)
                ce = ce * tf.pow(1.0 - pt, gamma)
            data_loss = tf.reduce_mean(ce * sw)
            loss = data_loss
            if prox:
                pen = tf.add_n([tf.reduce_sum(tf.square(v - r)) for v, r in zip(model.trainable_variables, ref)])
                loss = data_loss + 0.5 * mu * pen
        grads = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return data_loss
    return step


def run_local(model, step, X, y, cw, epochs, bs, rng, ref=None, mu=0.0, log=None):
    """Train for `epochs` passes. X may be a memory-mapped array (read batch by batch)."""
    import tensorflow as tf
    n = len(y)
    n_blocks = (n + bs - 1) // bs
    if ref is None:
        ref = [tf.constant(0.0) for _ in model.trainable_variables]
    mu_t = tf.constant(mu, tf.float32)
    t0, tot, seen = time.time(), 0.0, 0
    for ep in range(epochs):
        for b in rng.permutation(n_blocks):
            s, e = b * bs, min((b + 1) * bs, n)
            xb = tf.constant(np.asarray(X[s:e], dtype=np.float32))
            yb = y[s:e]
            loss = step(xb, tf.constant(yb), tf.constant(cw[yb]), ref, mu_t)
            tot += float(loss) * (e - s)
            seen += e - s
        if log:
            log(ep + 1, time.time() - t0, tot / seen)
    return time.time() - t0, tot / seen


def evaluate_model(model, X, y, n_classes=6, step=8192):
    """test loss (plain cross entropy), accuracy, macro F1 over classes present, recall per class (-1 = absent)"""
    n = len(y)
    probs = np.empty((n, n_classes), np.float32)
    for s in range(0, n, step):
        probs[s:s + step] = model.predict(np.asarray(X[s:s + step], dtype=np.float32), verbose=0)
    loss = float(-np.log(np.clip(probs[np.arange(n), y], 1e-7, 1)).mean())
    pred = probs.argmax(1)
    acc = float((pred == y).mean())
    rec, f1s = [], []
    for c in range(n_classes):
        sup = int((y == c).sum())
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        if sup > 0:
            r = tp / sup
            p = tp / (tp + fp) if tp + fp else 0.0
            f1s.append(2 * p * r / (p + r) if p + r else 0.0)
            rec.append(float(r))
        else:
            rec.append(-1.0)
    return loss, acc, float(np.mean(f1s)), rec
