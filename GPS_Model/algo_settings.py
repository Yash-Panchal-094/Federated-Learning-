"""
algo_settings.py
================
The merging algorithms that are compared, with their settings.
Everything NOT listed here (model, features, data, rounds, epochs, batch size, class weights)
is identical for all of them, so only the merging rule changes.

  server   how the server merges the clients: avg | avgm | adam | yogi | adagrad   (see fedagg.py)
  mu       FedProx penalty on the client (0 = off)
  lr       server step size (avg ignores it; avgm and the Adam family use it)
  momentum for avgm
You can change a value at start time without editing this file, for example:
    --set fedadam.lr=0.1 --set fedprox.mu=0.05
"""

ALGOS = {
    "fedavg":       dict(server="avg",   mu=0.0,  lr=1.0),
    "fedprox":      dict(server="avg",   mu=0.001, lr=1.0),
    "fedavgm":      dict(server="avgm",  mu=0.0,  lr=1.0,  momentum=0.5),
    "fedadam":      dict(server="adam",  mu=0.0,  lr=0.03,  beta1=0.9, beta2=0.99, tau=1e-3),
    "fedyogi":      dict(server="yogi",  mu=0.0,  lr=0.03,  beta1=0.9, beta2=0.99, tau=1e-3),
    "fedprox_adam": dict(server="adam",  mu=0.001, lr=0.03,  beta1=0.9, beta2=0.99, tau=1e-3),
}

# settings shared by every algorithm
COMMON = dict(epochs=3, label_smoothing=0.0, gamma=0.0)

# How these values were chosen for GPS_Model (validation runs 7 and 8, never the test runs; macro F1, last 3 of 8 rounds;
# plain FedAvg = 0.863). Full results: tuning_logs/gps_algorithm_tuning_val.jsonl
#   fedprox mu        0.001 -> 0.862 | 0.01 -> 0.833 | 0.1 -> 0.793
#   fedadam lr        0.03 -> 0.808 | 0.1 -> 0.803 | 0.3 -> 0.592 (unstable)
#   fedyogi lr        0.03 -> 0.812 | 0.1 -> 0.817 (final round drops) | 0.3 -> 0.624 (unstable); 0.03 kept for both Adam types
#   fedavgm           momentum 0.5, lr 1.0 -> 0.873 | 0.9, lr 1.0 -> 0.849
# (The Main_Model values were mu 0.01 and lr 0.1; GPS data preferred smaller values.)
