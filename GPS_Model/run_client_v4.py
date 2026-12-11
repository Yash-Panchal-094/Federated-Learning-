"""
run_client_v4.py
================
The client that runs ON EACH RASPBERRY PI. Start it once; the server decides, round by
round, which merging algorithm is used, so all algorithms run in the same session.

Usage (example, node N1 on pi-1):
    python run_client_v4.py --server_ip 10.179.1.186 --data_dir ./node_N1

The client only needs the server's IP and its own data folder. The model, the settings
and the algorithm all come from the server, so every Pi always uses the same ones.
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import flwr as fl

from model_common2 import build_model
from local_train import make_step, run_local, evaluate_model


class NodeClient(fl.client.NumPyClient):
    def __init__(self, a):
        import tensorflow as tf
        self.tf = tf
        d = Path(a.data_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.node = self.meta["node"]
        self.k = len(self.meta['classes'])
        self.Xtr = np.load(d / "X_train.npy", mmap_mode="r")      # read from disk, batch by batch
        self.Xte = np.load(d / "X_test.npy", mmap_mode="r")
        self.ytr = np.load(d / "y_train.npy").astype(np.int64)
        self.yte = np.load(d / "y_test.npy").astype(np.int64)
        if a.n_train:
            self.Xtr, self.ytr = self.Xtr[:a.n_train], self.ytr[:a.n_train]
        if a.n_test:
            self.Xte, self.yte = self.Xte[:a.n_test], self.yte[:a.n_test]
        self.bs = a.batch_size
        self.rngs = {}
        self.cw = np.array(json.loads((d / "class_weights_global.json").read_text())["category"], dtype=np.float32)
        self.n_features = self.Xtr.shape[1]
        self.models = {}
        self.log_path = Path(a.log_dir) / f"{self.node}_v4_client_log.csv"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", newline="") as f:
            csv.writer(f).writerow(["server_round", "algo", "phase", "seconds", "loss", "accuracy", "macro_f1"])
        print(f"[client {self.node}] V4 run  train rows={len(self.ytr)}  test rows={len(self.yte)}  features={self.n_features}")
        print(f"[client {self.node}] train class counts:", {c: int((self.ytr == i).sum()) for i, c in enumerate(self.meta['classes'])})

    def _get(self, cfg):
        """one model + optimiser per algorithm, so algorithms never mix"""
        key = cfg["algo"]
        if key not in self.models:
            self.tf.keras.utils.set_random_seed(int(cfg["seed"]))
            self.rngs[key] = np.random.default_rng(int(self.node[1:]) + 100 * int(cfg["seed"]))   # same batch order for every algorithm
            m = build_model(cfg["model"], self.n_features, self.k)
            m.optimizer.build(m.trainable_variables)
            step = make_step(m, prox=float(cfg["mu"]) > 0, label_smoothing=float(cfg["label_smoothing"]),
                             gamma=float(cfg["gamma"]), n_classes=self.k)
            self.models[key] = (m, step)
        return self.models[key]

    def get_parameters(self, config):
        return build_model(config.get("model"), self.n_features, self.k).get_weights()

    def _load(self, cfg, parameters):
        m, step = self._get(cfg)
        m.set_weights(parameters)
        return m, step

    def fit(self, parameters, config):
        tf = self.tf
        rnd, algo, mu = int(config["server_round"]), config["algo"], float(config["mu"])
        m, step = self._load(config, parameters)
        ref = [tf.constant(np.asarray(p)) for p in parameters] if mu > 0 else None   # FedProx: stay close to these
        print(f"[client {self.node}] round {rnd} ({algo}): training {int(config['epochs'])} epochs ...")
        secs, tl = run_local(m, step, self.Xtr, self.ytr, self.cw, int(config["epochs"]), self.bs, self.rngs[algo], ref, mu,
                             log=lambda ep, s, l: print(f"[client {self.node}]   epoch {ep}/{int(config['epochs'])} done ({s:.0f}s, running loss {l:.4f})"))
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([rnd, algo, "fit", round(secs, 1), round(tl, 5), "", ""])
        return m.get_weights(), len(self.ytr), {"train_loss": tl, "fit_seconds": secs, "node": self.node}

    def evaluate(self, parameters, config):
        rnd, algo = int(config["server_round"]), config["algo"]
        m, _ = self._load(config, parameters)
        t0 = time.time()
        loss, acc, f1, rec = evaluate_model(m, self.Xte, self.yte, self.k)
        print(f"[client {self.node}] round {rnd} ({algo}): test loss={loss:.4f} accuracy={acc:.4f} macro_f1={f1:.4f}  ({time.time() - t0:.0f}s)")
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([rnd, algo, "eval", round(time.time() - t0, 1), round(loss, 5), round(acc, 5), round(f1, 5)])
        return loss, len(self.yte), {"accuracy": acc, "macro_f1": f1, "node": self.node, **{f"recall_{i}": r for i, r in enumerate(rec)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server_ip", required=True, help="the Victus laptop's IP address")
    ap.add_argument("--server_port", type=int, default=8080)
    ap.add_argument("--data_dir", required=True, help="the node_N? folder for THIS client")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=0, help="use only the first N training rows (0 = all)")
    ap.add_argument("--n_test", type=int, default=0, help="use only the first N test rows (0 = all)")
    ap.add_argument("--log_dir", default="./client_logs")
    a = ap.parse_args()
    c = NodeClient(a)
    print(f"[client {c.node}] connecting to {a.server_ip}:{a.server_port} ...")
    fl.client.start_client(server_address=f"{a.server_ip}:{a.server_port}", client=c.to_client())
    print(f"[client {c.node}] finished.")


if __name__ == "__main__":
    main()
