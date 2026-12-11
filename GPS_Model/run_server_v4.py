"""
run_server_v4.py
================
Run this ON THE VICTUS LAPTOP (server only, never a client).

One session runs several merging algorithms one after another. The four Pis stay
connected the whole time. Every algorithm starts from the SAME starting weights and
uses the same model, data, epochs and batch size, so only the merging rule differs.

Usage:
    py -3.12 run_server_v4.py --algos fedavg,fedprox,fedavgm,fedadam,fedyogi --rounds 15 --min_clients 4 --run_name v4_fold5

Results go to a new folder  results_v4/<run_name>/  :
    <algo>_history.csv   one row per round for the shared model
    <algo>_clients.csv   one row per round per node
    config.json          every setting used (for the paper)
The server refuses to start if that folder already exists (add --overwrite to allow it).
To run only some algorithms, or to continue after a stop, give a different --run_name and --algos.
"""
import argparse, csv, json, shutil, time
from pathlib import Path

import numpy as np
import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from model_common2 import build_model, MODEL
from fedagg import Server
from algo_settings import ALGOS, COMMON

HIST = ["round", "global_round", "algo", "n_clients", "n_train_rows", "train_loss", "eval_loss", "eval_accuracy",
        "eval_macro_f1", "weight_norm", "weight_change", "round_seconds"]
CLI = ["round", "global_round", "algo", "node", "n_train", "train_loss", "fit_seconds", "n_test", "test_loss",
       "accuracy", "macro_f1"] + [f"recall_{i}" for i in range(6)]   # extra recall columns stay -1 when a task has fewer classes


def flat(ws):
    return np.concatenate([np.asarray(w).ravel() for w in ws])


class Csv:
    def __init__(self, path, fields):
        self.path, self.fields = Path(path), fields
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    def log(self, **row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow({k: row.get(k, "") for k in self.fields})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", default="fedavg,fedprox,fedavgm,fedadam,fedyogi")
    ap.add_argument("--rounds", type=int, default=15, help="rounds PER algorithm")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--min_clients", type=int, default=4)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n_features", type=int, default=97, help="Main_Model 97, GPS_Model 59")
    ap.add_argument("--n_classes", type=int, default=6, help="Main_Model 6, GPS_Model 4")
    ap.add_argument("--set", action="append", default=[], help="change a setting, e.g. --set fedadam.lr=0.1")
    ap.add_argument("--seed", type=int, default=0, help="random seed (starting weights and batch order)")
    ap.add_argument("--run_name", default="v4_fold5")
    ap.add_argument("--out_dir", default="./results_v4")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    names = [m.strip() for m in a.algos.split(",") if m.strip()]
    cfgs = {n: dict(ALGOS[n]) for n in names}
    for s in a.set:
        key, val = s.split("=")
        n, k = key.split(".")
        cfgs[n][k] = float(val)
    out = Path(a.out_dir) / a.run_name
    if out.exists() and not a.overwrite:
        raise SystemExit(f"[server] {out} already exists. Pick a new --run_name (or add --overwrite).")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    R, total = a.rounds, a.rounds * len(names)
    (out / "config.json").write_text(json.dumps({"algos": cfgs, "common": COMMON, "model": a.model, "n_features": a.n_features, "n_classes": a.n_classes,
                                                 "rounds_per_algo": R, "min_clients": a.min_clients, "seed": a.seed}, indent=2))

    import tensorflow as tf
    tf.keras.utils.set_random_seed(a.seed)
    init = build_model(a.model, a.n_features, a.n_classes).get_weights()
    cur = {n: [w.copy() for w in init] for n in names}
    srv = {n: Server(cfgs[n]["server"], lr=cfgs[n].get("lr", 1.0), beta1=cfgs[n].get("beta1", 0.9),
                     beta2=cfgs[n].get("beta2", 0.99), tau=cfgs[n].get("tau", 1e-3), momentum=cfgs[n].get("momentum", 0.9))
           for n in names}
    hist = {n: Csv(out / f"{n}_history.csv", HIST) for n in names}
    per = {n: Csv(out / f"{n}_clients.csv", CLI) for n in names}
    st = {"row": {}, "per": {}, "t0": 0.0}

    def algo_of(r): return names[(r - 1) // R]
    def local(r): return (r - 1) % R + 1

    def cfg(r):
        n = algo_of(r)
        return {"algo": n, "server_round": r, "model": a.model, "seed": a.seed, "mu": float(cfgs[n]["mu"]),
                "epochs": int(COMMON["epochs"]), "label_smoothing": float(COMMON["label_smoothing"]), "gamma": float(COMMON["gamma"])}

    class Strat(fl.server.strategy.FedAvg):
        def configure_fit(self, server_round, parameters, client_manager):
            n = algo_of(server_round)
            print(f"\n[server] ===== round {server_round}/{total}  algorithm={n}  (round {local(server_round)}/{R} of this algorithm) =====")
            ins = super().configure_fit(server_round, ndarrays_to_parameters(cur[n]), client_manager)
            st["row"] = {"round": local(server_round), "global_round": server_round, "algo": n}
            st["t0"], st["per"] = time.time(), {}
            return ins

        def aggregate_fit(self, server_round, results, failures):
            n = algo_of(server_round)
            if failures:
                print(f"[server] WARNING: {len(failures)} client(s) failed in fit")
            if not results:
                return None, {}
            ws = [parameters_to_ndarrays(r.parameters) for _, r in results]
            ns = [r.num_examples for _, r in results]
            new = srv[n].merge(cur[n], ws, ns)
            change = float(np.linalg.norm(flat(new) - flat(cur[n])))
            cur[n] = new
            n_tot = sum(ns)
            row = st["row"]
            row.update(n_clients=len(results), n_train_rows=n_tot, weight_norm=round(float(np.linalg.norm(flat(new))), 5),
                       weight_change=round(change, 5),
                       train_loss=round(sum(r.num_examples * r.metrics["train_loss"] for _, r in results) / n_tot, 5))
            for _, r in results:
                node = r.metrics.get("node", "?")
                st["per"][node] = {"node": node, "n_train": r.num_examples, "train_loss": round(r.metrics["train_loss"], 5),
                                   "fit_seconds": round(r.metrics["fit_seconds"], 1)}
                print(f"[server]   {node}: trained on {r.num_examples} rows, loss={r.metrics['train_loss']:.4f}, {r.metrics['fit_seconds']:.0f}s")
            return ndarrays_to_parameters(new), {}

        def aggregate_evaluate(self, server_round, results, failures):
            n = algo_of(server_round)
            if failures:
                print(f"[server] WARNING: {len(failures)} client(s) failed in evaluate")
            loss, met = super().aggregate_evaluate(server_round, results, failures)
            n_tot = sum(r.num_examples for _, r in results)
            row = st["row"]
            row["eval_loss"] = round(float(loss), 5)
            row["eval_accuracy"] = round(sum(r.num_examples * r.metrics["accuracy"] for _, r in results) / n_tot, 5)
            row["eval_macro_f1"] = round(sum(r.num_examples * r.metrics["macro_f1"] for _, r in results) / n_tot, 5)
            row["round_seconds"] = round(time.time() - st["t0"], 1)
            for _, r in results:
                node = r.metrics.get("node", "?")
                d = st["per"].setdefault(node, {"node": node})
                d.update(round=row["round"], global_round=server_round, algo=n, n_test=r.num_examples, test_loss=round(r.loss, 5),
                         accuracy=round(r.metrics["accuracy"], 5), macro_f1=round(r.metrics["macro_f1"], 5))
                for i in range(6):
                    d[f"recall_{i}"] = round(r.metrics.get(f"recall_{i}", -1.0), 5)
                print(f"[server]   {node}: test loss={r.loss:.4f} acc={r.metrics['accuracy']:.4f} macro_f1={r.metrics['macro_f1']:.4f}")
            hist[n].log(**row)
            for d in st["per"].values():
                per[n].log(**d)
            print(f"[server] round {server_round} done: {n}  eval_loss={row['eval_loss']} acc={row['eval_accuracy']} "
                  f"macro_f1={row['eval_macro_f1']} ({row['round_seconds']}s)")
            return loss, met

    strat = Strat(fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=a.min_clients, min_evaluate_clients=a.min_clients,
                  min_available_clients=a.min_clients, on_fit_config_fn=cfg, on_evaluate_config_fn=cfg,
                  initial_parameters=ndarrays_to_parameters(init))
    print(f"[server] model={a.model}  algorithms in order: {names}, {R} rounds each = {total} rounds in total")
    for n in names:
        print(f"[server]   {n}: {cfgs[n]}")
    print(f"[server] waiting for {a.min_clients} clients on port {a.port};  results -> {out}")
    fl.server.start_server(server_address=f"0.0.0.0:{a.port}", config=fl.server.ServerConfig(num_rounds=total), strategy=strat)
    print("\n[server] Done. Results are in", out)


if __name__ == "__main__":
    main()
