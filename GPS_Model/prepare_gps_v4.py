"""
prepare_gps_v4.py
=================
Turns the 40 GPS_Model files (N1..N4 x run01..run10) into one ready-to-train folder per node,
in exactly the same layout as prepare_data_v4.py (X_train.npy, y_train.npy, meta.json ...).

What is different from the Main_Model files
  * 7 columns only: Run, Timestamp, GPS_Fix, Latitude, Longitude, GPS_Category, GPS_Label
  * 4 classes (not 6): normal, gps_fault, tamper_theft, relocation
      gps_fault    = the GPS itself misbehaves (no fix, frozen, jumping, loose antenna, dead module)
      tamper_theft = the box is slowly or suddenly moved away (displaced, theft)
      relocation   = the box was officially moved to a new place (no fix while it travels)
  * N3 and N4 never have "relocation" (their count is 0 in every run). Their recall for it is
    reported as -1 = absent. This is part of the non-IID nature of the data.
  * the GPS_Label column (7+ detailed labels) is NOT used as input or as the answer here. It is only
    stored for reporting (per detailed label counts in meta.json).

Features (all look only BACKWARDS in time, positions are turned into metres):
  position is measured in metres from the FIRST valid fix of the same run, so nodes at different
  places on the map become comparable. Distances are log-scaled (log1p) because they have long tails.
  --features v1 : 36 features, --features v2 : 59 features (adds 3-day and long-memory ones)

Folds: same as before. Fold k tests on runs (2k-1, 2k). Default fold 5 (test runs 9, 10).

Usage (real run):
    python prepare_gps_v4.py --src ./GPS_Model --out ./gps_node_data --fold 5
Usage (laptop tuning only, never touches the test runs):
    python prepare_gps_v4.py --src ./GPS_Model --out ./gps_tune --fold 5 --val_runs 7 8 --n_train 120000 --n_val 40000 --n_test 20000
"""
import argparse, json, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["normal", "gps_fault", "tamper_theft", "relocation"]
NODES = {"N1": "haul_road", "N2": "deep_pit", "N3": "fire_zone", "N4": "office_workshop"}
N_TRAIN, N_TEST, SEED = 700_000, 140_000, 42
M_PER_DEG_LAT = 111_320.0


def read_run(path):
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["Timestamp"])
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def runlen(flag):
    """length of the current streak of True values (0 where flag is False)"""
    f = flag.astype(bool)
    grp = (~f).cumsum()
    return f.groupby(grp).cumsum().astype(float)


def features(df, level="v2"):
    idx = pd.DatetimeIndex(df["ts"])
    fix = df["GPS_Fix"].to_numpy(float)
    lat = df["Latitude"].to_numpy(float)
    lon = df["Longitude"].to_numpy(float)
    ok = (fix > 0) & ~np.isnan(lat) & ~np.isnan(lon)
    first = np.flatnonzero(ok)
    lat0, lon0 = (lat[first[0]], lon[first[0]]) if len(first) else (0.0, 0.0)
    kx = M_PER_DEG_LAT * np.cos(np.deg2rad(lat0 if lat0 else 23.7))
    x = np.where(ok, (lon - lon0) * kx, np.nan)
    y = np.where(ok, (lat - lat0) * M_PER_DEG_LAT, np.nan)
    S = pd.DataFrame({"x": x, "y": y, "fix": fix, "ok": ok.astype(float)}, index=idx)
    xf, yf = S["x"].ffill().fillna(0.0), S["y"].ffill().fillna(0.0)      # last known position

    out = {}
    out["fix"] = S["fix"]
    ts_sec = idx.values.astype("datetime64[s]").astype(np.int64)
    gap = np.r_[0.0, np.diff(ts_sec) / 60.0]
    out["gap_min"] = pd.Series(np.minimum(gap, 120), index=idx)
    hr = idx.hour + idx.minute / 60
    out["hour_sin"] = pd.Series(np.sin(2 * np.pi * hr / 24), index=idx)
    out["hour_cos"] = pd.Series(np.cos(2 * np.pi * hr / 24), index=idx)
    out["day_frac"] = pd.Series((idx - pd.Timestamp("2026-04-01")).total_seconds() / (90 * 86400), index=idx)

    # --- how often is there a fix? ---
    nofix = 1.0 - S["ok"]
    for w in ("10min", "60min", "360min", "1440min"):
        out[f"nofix_frac{w}"] = nofix.rolling(w).mean()
    out["nofix_streak"] = np.log1p(runlen(nofix > 0))
    # minutes since the last valid fix
    last_ok_t = pd.Series(np.where(ok, ts_sec, np.nan), index=idx).ffill()
    out["min_since_fix"] = np.log1p(np.minimum(((ts_sec - last_ok_t.to_numpy()) / 60.0), 1440.0))
    out["min_since_fix"] = out["min_since_fix"].fillna(np.log1p(1440.0)) if hasattr(out["min_since_fix"], "fillna") else out["min_since_fix"]
    out["min_since_fix"] = pd.Series(np.nan_to_num(np.asarray(out["min_since_fix"], float), nan=np.log1p(1440.0)), index=idx)
    out["fix_changes60"] = S["fix"].diff().abs().rolling("60min").sum()

    # --- movement between consecutive valid fixes ---
    dx, dy = xf.diff().fillna(0.0), yf.diff().fillna(0.0)
    step = np.hypot(dx, dy).where(S["ok"] > 0, 0.0)          # metres moved since previous row, only when this row has a fix
    out["step"] = np.log1p(step)
    for w in ("10min", "60min", "360min"):
        r = step.rolling(w)
        out[f"step_mean{w}"] = np.log1p(r.mean())
        out[f"step_max{w}"] = np.log1p(r.max())
    out["step_std60"] = np.log1p(step.rolling("60min").std())
    same = ((dx == 0) & (dy == 0) & (S["ok"] > 0)).astype(float)   # position exactly unchanged
    out["frozen_streak"] = np.log1p(runlen(same > 0))
    for w in ("10min", "60min", "360min"):
        out[f"frozen_frac{w}"] = same.rolling(w).mean()
    out["jump_cnt60"] = (step > 15).astype(float).rolling("60min").sum()
    out["jump_cnt360"] = (step > 15).astype(float).rolling("360min").sum()
    # shake of the position (jitter) over recent windows
    for w in ("10min", "60min", "360min"):
        out[f"pos_std{w}"] = np.log1p(np.hypot(xf.rolling(w).std().fillna(0), yf.rolling(w).std().fillna(0)))

    # --- how far from where it used to be ---
    out["dist_start"] = np.log1p(np.hypot(xf, yf))
    for w, nm in (("60min", "1h"), ("360min", "6h"), ("1440min", "24h")):
        mx, my = xf.rolling(w).mean(), yf.rolling(w).mean()
        out[f"dist_mean{nm}"] = np.log1p(np.hypot(xf - mx, yf - my).fillna(0))
    for n, nm in ((60, "1h"), (360, "6h"), (1440, "24h")):   # net displacement over the last n rows (about n minutes)
        out[f"net_disp{nm}"] = np.log1p(np.hypot(xf - xf.shift(n), yf - yf.shift(n)).fillna(0))
    out["drift_x_6h"] = (xf - xf.shift(360)).fillna(0) / 100.0
    out["drift_y_6h"] = (yf - yf.shift(360)).fillna(0) / 100.0
    out["nodir_ratio6h"] = (np.hypot(xf - xf.shift(360), yf - yf.shift(360)).fillna(0) / (step.rolling("360min").sum() + 1.0))

    if level == "v2":
        for w, nm in (("4320min", "72h"),):
            mx, my = xf.rolling(w).mean(), yf.rolling(w).mean()
            out[f"dist_mean{nm}"] = np.log1p(np.hypot(xf - mx, yf - my).fillna(0))
            out[f"pos_std{nm}"] = np.log1p(np.hypot(xf.rolling(w).std().fillna(0), yf.rolling(w).std().fillna(0)))
        out["net_disp72h"] = np.log1p(np.hypot(xf - xf.shift(4320), yf - yf.shift(4320)).fillna(0))
        out["step_mean24h"] = np.log1p(step.rolling("1440min").mean())
        out["step_max24h"] = np.log1p(step.rolling("1440min").max())
        out["frozen_frac24h"] = same.rolling("1440min").mean()
        out["jump_cnt24h"] = (step > 15).astype(float).rolling("1440min").sum()
        out["fix_changes24h"] = S["fix"].diff().abs().rolling("1440min").sum()
        out["nofix_max_streak360"] = np.log1p(runlen(nofix > 0).rolling("360min").max())
        out["step_vs_24h"] = step.rolling("60min").mean() - step.rolling("1440min").mean()
        out["dist_start_diff6h"] = out["dist_start"] - out["dist_start"].shift(360)
        out["dist_mean1h_vs_24h"] = out["dist_mean1h"] - out["dist_mean24h"]
        out["pos_std_ratio"] = out["pos_std60min"] / (out["pos_std360min"] + 0.05)
        for nm in ("10min", "60min"):
            out[f"nofix_x_jump{nm}"] = out[f"nofix_frac{nm}"] * out["jump_cnt60"]
        out["rows_last60"] = pd.Series(1.0, index=idx).rolling("60min").sum()
        out["rows_last1440"] = pd.Series(1.0, index=idx).rolling("1440min").sum() / 1440.0
        out["step_std360"] = np.log1p(step.rolling("360min").std())
        out["fix_run_len"] = np.log1p(runlen(S["ok"] > 0))
        out["recent_fix_loss"] = (nofix.rolling("60min").mean() - nofix.rolling("1440min").mean())
    d = pd.DataFrame({k: (v if isinstance(v, pd.Series) else pd.Series(v, index=idx)) for k, v in out.items()})
    d = d.replace([np.inf, -np.inf], np.nan)
    return d.to_numpy(np.float32), list(d.columns)


def process(args):
    node, run, path, level = args
    df = read_run(path)
    X, names = features(df, level)
    y = df["GPS_Category"].map({c: i for i, c in enumerate(CLASSES)})
    if y.isna().any():
        raise ValueError(f"unknown category in {path}")
    lab = df["GPS_Label"].to_numpy()
    return node, run, X, y.to_numpy().astype(np.int8), np.full(len(df), run, np.int8), lab, names


def class_weights(y, k):
    """sqrt of inverse frequency, scaled so the average weight over the rows is 1"""
    cnt = np.bincount(y, minlength=k).astype(float)
    w = np.where(cnt > 0, (len(y) / (np.maximum(cnt, 1) * (cnt > 0).sum())) ** 0.5, 0.0)
    return (w / (w * cnt).sum() * len(y)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="./gps_node_data")
    ap.add_argument("--fold", type=int, default=5, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--features", default="v2", choices=["v1", "v2"])
    ap.add_argument("--val_runs", type=int, nargs="*", default=[])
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
    for node, run, X, y, rn, lab, _ in res:
        split = "test" if run in test_runs else ("val" if run in val_runs else "train")
        pool[node][split].append((X, y, rn, lab))
    want = {"train": a.n_train, "val": a.n_val, "test": a.n_test}
    samples, s1, s2, cnt = {}, 0.0, 0.0, 0
    for node in NODES:
        for split in ("train", "val", "test"):
            if not pool[node][split]:
                continue
            cols = [np.concatenate([p[i] for p in pool[node][split]]) for i in range(4)]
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
    gw = {"category": class_weights(ycat, len(CLASSES))}
    for node in NODES:
        d = out / f"node_{node}"
        d.mkdir(exist_ok=True)
        meta = {"node": node, "area": NODES[node], "task": "gps_category", "classes": CLASSES, "features": names,
                "feature_level": a.features, "n_features": len(names), "fold": a.fold, "test_runs": test_runs,
                "val_runs": val_runs, "train_runs": train_runs}
        for split in ("train", "val", "test"):
            if (node, split) not in samples:
                continue
            (X, y, rn, lab), avail = samples[(node, split)]
            X = np.clip(np.nan_to_num((X - mu) / sd, nan=0.0), -10, 10).astype(np.float16)
            np.save(d / f"X_{split}.npy", X)
            np.save(d / f"y_{split}.npy", y)
            np.save(d / f"run_{split}.npy", rn)
            meta[f"n_{split}"] = int(len(X))
            meta[f"available_{split}"] = int(avail)
            meta[f"class_counts_{split}"] = {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
            u, c = np.unique(lab, return_counts=True)
            meta[f"label_counts_{split}"] = {str(k): int(v) for k, v in zip(u, c)}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        (d / "class_weights_global.json").write_text(json.dumps(gw))
        zp = out / f"node_{node}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(d.iterdir()):
                z.write(f, f"node_{node}/{f.name}")
        print(node, meta.get("n_train"), "train /", meta.get("n_val", 0), "val /", meta.get("n_test"), "test ->", zp, f"({zp.stat().st_size / 1e6:.0f} MB)")
    print("done")


if __name__ == "__main__":
    main()
