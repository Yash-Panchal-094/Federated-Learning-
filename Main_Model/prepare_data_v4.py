"""
prepare_data_v4.py
==================
Turns the 40 Main_Model files (N1..N4 x run01..run10) into one ready-to-train
folder per node. Each FL client only ever receives ITS OWN node's folder.

What is new compared with prepare_main_data.py (v3)
  * 100 features instead of 67 (--features v2). The extra ones look further back
    (3 days), look for stuck sensors, sudden jumps and drift, so the model has a
    better chance to find the hard "wrong_data" class. (--features v1 gives the old 67.)
  * the run number of every row is saved, so results can be checked run by run
  * an optional VALIDATION split by run (--val_runs 7 8). It is only for tuning
    on the laptop, never used for the real test.

Clean-up (same as before)
  - N3 writes -999 for a failed temperature / humidity read -> missing
  - humidity above 100 % is cut back to 100
  - odd values such as 0 V or -40 C are KEPT, they are the fault itself

Never used as model input (these are the answers):
  Label_Category, Label_Fault, Fail_in_1h, Fail_in_24h, Minutes_to_Failure, True_SoC_pct, True_SoH_pct

Folds: fold k tests on runs (2k-1, 2k) and trains on the other 8. Default fold 5 (test runs 9, 10).

Usage (real run, same as before):
    python prepare_data_v4.py --src ./Main_Model --out ./node_data_v4 --fold 5
Usage (laptop tuning only):
    python prepare_data_v4.py --src ./Main_Model --out ./tune_data --fold 5 --val_runs 7 8 --n_train 120000 --n_val 40000 --n_test 20000
"""
import argparse, json, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["normal", "wrong_data", "sensor_failure", "battery_failure", "not_charging", "hardware_failure"]
NODES = {"N1": "haul_road", "N2": "deep_pit", "N3": "fire_zone", "N4": "office_workshop"}
N_TRAIN, N_TEST, SEED = 700_000, 140_000, 42
COLS = {"Run": "run", "Timestamp": "ts", "Battery_Voltage_V": "volt", "Temperature_C": "temp",
        "Humidity_pct": "hum", "Low_Battery_Alert": "alert", "SoC_Device_Est_pct": "soc_dev",
        "Label_Category": "cat", "Label_Fault": "fault", "Fail_in_1h": "f1h", "Fail_in_24h": "f24",
        "Minutes_to_Failure": "mtf", "True_SoC_pct": "soc", "True_SoH_pct": "soh"}


def read_run(path):
    df = pd.read_csv(path).rename(columns=COLS)
    df["ts"] = pd.to_datetime(df["ts"])
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def features(df, level="v2"):
    """Past-only features for one run of one node. Returns (X float32, names)."""
    d = pd.DataFrame(index=pd.DatetimeIndex(df["ts"]))
    volt = df["volt"].to_numpy(float)
    temp = df["temp"].where(df["temp"] != -999).to_numpy(float)
    hum = df["hum"].where(df["hum"] != -999).clip(upper=100).to_numpy(float)
    d["volt"], d["temp"], d["hum"] = volt, temp, hum
    d["temp_na"] = np.isnan(temp).astype(float)
    d["hum_na"] = np.isnan(hum).astype(float)
    d["alert"] = df["alert"].to_numpy(float)
    d["soc_dev"] = df["soc_dev"].to_numpy(float)
    ts = d.index
    d["gap_min"] = np.minimum(np.r_[0, np.diff(ts.values).astype("timedelta64[s]").astype(float) / 60], 120)
    hr = ts.hour + ts.minute / 60
    d["hour_sin"] = np.sin(2 * np.pi * hr / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    d["day_frac"] = (ts - pd.Timestamp("2026-04-01")).total_seconds() / (90 * 86400)

    out = {}
    for name in ("volt", "temp", "hum"):
        for w in ("10min", "60min", "360min"):
            r = d[name].rolling(w)
            out[f"{name}_mean{w}"] = r.mean()
            out[f"{name}_std{w}"] = r.std()
            out[f"{name}_min{w}"] = r.min()
            out[f"{name}_max{w}"] = r.max()
    for name in ("volt", "temp", "hum"):
        out[f"{name}_vs_mean60"] = d[name] - out[f"{name}_mean60min"]
        out[f"{name}_diff1"] = d[name].diff()
    out["volt_trend"] = out["volt_mean10min"] - out["volt_mean360min"]
    out["volt_mean24h"] = d["volt"].rolling("1440min").mean()
    out["volt_min24h"] = d["volt"].rolling("1440min").min()
    out["temp_mean24h"] = d["temp"].rolling("1440min").mean()
    out["hum_mean24h"] = d["hum"].rolling("1440min").mean()
    out["alert_max60"] = d["alert"].rolling("60min").max()
    out["alert_max24h"] = d["alert"].rolling("1440min").max()
    out["temp_na_frac60"] = d["temp_na"].rolling("60min").mean()
    out["hum_na_frac60"] = d["hum_na"].rolling("60min").mean()
    out["soc_dev_mean60"] = d["soc_dev"].rolling("60min").mean()
    out["soc_dev_vs_mean60"] = d["soc_dev"] - out["soc_dev_mean60"]
    out["volt_zero_frac60"] = (d["volt"] < 1).astype(float).rolling("60min").mean()
    one = pd.Series(1.0, index=d.index)
    out["rows_last60"] = one.rolling("60min").sum()
    out["rows_last360"] = one.rolling("360min").sum()

    if level == "v2":
        # --- longer memory: 24 h and 3 days ---
        for name in ("volt", "temp", "hum"):
            r24, r72 = d[name].rolling("1440min"), d[name].rolling("4320min")
            out[f"{name}_std24h"] = r24.std()
            out[f"{name}_max24h"] = r24.max()
            out[f"{name}_mean72h"] = r72.mean()
            out[f"{name}_std72h"] = r72.std()
            m24 = out[f"{name}_mean24h"] if f"{name}_mean24h" in out else r24.mean()
            out[f"{name}_vs_mean24h"] = d[name] - m24
            out[f"{name}_vs_mean72h"] = d[name] - out[f"{name}_mean72h"]
            # sudden jumps and stuck values in the last hour
            ad = d[name].diff().abs()
            out[f"{name}_maxjump60"] = ad.rolling("60min").max()
            out[f"{name}_stuck60"] = (ad == 0).astype(float).rolling("60min").mean()
        out["temp_trend"] = out["temp_mean10min"] - out["temp_mean360min"]
        out["hum_trend"] = out["hum_mean10min"] - out["hum_mean360min"]
        out["soc_dev_std60"] = d["soc_dev"].rolling("60min").std()
        out["soc_dev_diff1"] = d["soc_dev"].diff()
        out["soc_dev_mean24h"] = d["soc_dev"].rolling("1440min").mean()
        out["gap_max60"] = d["gap_min"].rolling("60min").max()
    d = pd.concat([d, pd.DataFrame(out)], axis=1)
    d = d.replace([np.inf, -np.inf], np.nan)
    return d.to_numpy(np.float32), list(d.columns)


def process(args):
    node, run, path, level = args
    df = read_run(path)
    X, names = features(df, level)
    y = df["cat"].map({c: i for i, c in enumerate(CLASSES)})
    if y.isna().any():
        raise ValueError(f"unknown category in {path}")
    return (node, run, X, y.to_numpy().astype(np.int8), df["f1h"].to_numpy(np.int8),
            df["f24"].to_numpy(np.int8), np.full(len(df), run, np.int8), names)


def class_weights(y, k):
    """sqrt of inverse frequency, scaled so the average weight over the rows is 1"""
    cnt = np.bincount(y, minlength=k).astype(float)
    w = np.where(cnt > 0, (len(y) / (np.maximum(cnt, 1) * (cnt > 0).sum())) ** 0.5, 0.0)
    return (w / (w * cnt).sum() * len(y)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder holding the 40 files (sub-folders are searched)")
    ap.add_argument("--out", default="./node_data_v4")
    ap.add_argument("--fold", type=int, default=5, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--features", default="v2", choices=["v1", "v2"])
    ap.add_argument("--val_runs", type=int, nargs="*", default=[], help="runs kept out of training for tuning only")
    ap.add_argument("--n_train", type=int, default=N_TRAIN)
    ap.add_argument("--n_val", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=N_TEST)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    test_runs = [2 * a.fold - 1, 2 * a.fold]
    val_runs = list(a.val_runs)
    train_runs = [r for r in range(1, 11) if r not in test_runs and r not in val_runs]
    print(f"fold {a.fold}: test runs {test_runs}, validation runs {val_runs}, train runs {train_runs}")

    jobs = []
    for node, area in NODES.items():
        for run in range(1, 11):
            hits = sorted(src.rglob(f"{node}_{area}_run{run:02d}.csv"))
            if not hits:
                raise FileNotFoundError(f"missing {node}_{area}_run{run:02d}.csv under {src}")
            jobs.append((node, run, hits[0], a.features))
    print(f"building {a.features} features for {len(jobs)} files ...")
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(process, jobs))
    names = res[0][-1]
    print(f"{len(names)} features per row")

    rng = np.random.default_rng(SEED)
    pool = {n: {"train": [], "val": [], "test": []} for n in NODES}
    for node, run, X, y, f1, f24, rn, _ in res:
        split = "test" if run in test_runs else ("val" if run in val_runs else "train")
        pool[node][split].append((X, y, f1, f24, rn))

    want = {"train": a.n_train, "val": a.n_val, "test": a.n_test}
    samples, s1, s2, cnt = {}, 0.0, 0.0, 0
    for node in NODES:
        for split in ("train", "val", "test"):
            if not pool[node][split]:
                continue
            cols = [np.concatenate([p[i] for p in pool[node][split]]) for i in range(5)]
            avail = len(cols[0])
            if avail < want[split]:
                raise ValueError(f"{node} {split}: only {avail} rows, need {want[split]}")
            idx = rng.permutation(avail)[:want[split]]
            samples[(node, split)] = ([c[idx] for c in cols], avail)
        Xt = samples[(node, "train")][0][0]
        s1 = s1 + np.nansum(Xt, axis=0, dtype=np.float64)
        s2 = s2 + np.nansum(Xt.astype(np.float64) ** 2, axis=0)
        cnt = cnt + np.sum(~np.isnan(Xt), axis=0)
    mu = s1 / cnt
    sd = np.sqrt(np.maximum(s2 / cnt - mu ** 2, 0)) + 1e-6
    np.savez(out / "shared_scaler.npz", mu=mu, sd=sd, names=np.array(names))

    ycat = np.concatenate([samples[(n, "train")][0][1] for n in NODES]).astype(np.int64)
    y24 = np.concatenate([samples[(n, "train")][0][3] for n in NODES]).astype(np.int64)
    gw = {"category": class_weights(ycat, 6), "fail24": class_weights(y24, 2)}

    for node in NODES:
        d = out / f"node_{node}"
        d.mkdir(exist_ok=True)
        meta = {"node": node, "area": NODES[node], "classes": CLASSES, "features": names, "feature_level": a.features,
                "n_features": len(names), "fold": a.fold, "test_runs": test_runs, "val_runs": val_runs,
                "train_runs": train_runs}
        for split in ("train", "val", "test"):
            if (node, split) not in samples:
                continue
            (X, y, f1, f24, rn), avail = samples[(node, split)]
            X = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -10, 10).astype(np.float16)
            np.save(d / f"X_{split}.npy", X)
            np.save(d / f"y_{split}.npy", y)
            np.save(d / f"run_{split}.npy", rn)
            np.save(d / f"f1h_{split}.npy", f1)
            np.save(d / f"f24_{split}.npy", f24)
            meta[f"n_{split}"] = int(len(X))
            meta[f"available_{split}"] = int(avail)
            meta[f"class_counts_{split}"] = {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        (d / "class_weights_global.json").write_text(json.dumps(gw))
        zp = out / f"node_{node}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(d.iterdir()):
                z.write(f, f"node_{node}/{f.name}")
        print(node, meta.get("n_train"), "train /", meta.get("n_val", 0), "val /", meta.get("n_test"), "test ->", zp,
              f"({zp.stat().st_size / 1e6:.0f} MB)")
    print("done")


if __name__ == "__main__":
    main()
