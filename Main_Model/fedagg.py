"""
fedagg.py
=========
How the server MERGES the clients' weights into the next shared model.
Used by run_server_v4.py (the real run) and by sim_fl.py (the laptop simulation).

  avg      plain average (FedAvg). Clients with more rows count more.
  avgm     FedAvgM: average, then a "momentum" step, so the model keeps moving in a direction
           that has been good for several rounds.
  adam     FedAdam: the average change is fed into an Adam-style rule (own step size per weight).
  yogi     FedYogi: like FedAdam, but its running estimate reacts more gently (steadier).
  adagrad  FedAdagrad: like FedAdam but without forgetting old changes.

FedProx is NOT here, because it changes the client's training (see local_train.py, option mu).
The server rule and mu can be combined, e.g. "FedProx + FedAdam".
(Server rules follow Reddi et al., "Adaptive Federated Optimization", ICLR 2021.)
"""
import numpy as np


def weighted_average(client_weights, n_examples):
    tot = float(sum(n_examples))
    return [sum(w[i] * (n / tot) for w, n in zip(client_weights, n_examples)) for i in range(len(client_weights[0]))]


class Server:
    def __init__(self, kind="avg", lr=1.0, beta1=0.9, beta2=0.99, tau=1e-3, momentum=0.9):
        self.kind, self.lr, self.b1, self.b2, self.tau, self.mom = kind, lr, beta1, beta2, tau, momentum
        self.m = None
        self.v = None

    def merge(self, global_w, client_weights, n_examples):
        avg = weighted_average(client_weights, n_examples)
        if self.kind == "avg":
            return avg
        delta = [a - g for a, g in zip(avg, global_w)]
        if self.kind == "avgm":
            if self.m is None:
                self.m = [np.zeros_like(d) for d in delta]
            self.m = [self.mom * m + d for m, d in zip(self.m, delta)]
            return [g + self.lr * m for g, m in zip(global_w, self.m)]
        if self.m is None:
            self.m = [np.zeros_like(d) for d in delta]
            self.v = [np.zeros_like(d) for d in delta]
        self.m = [self.b1 * m + (1 - self.b1) * d for m, d in zip(self.m, delta)]
        d2 = [d * d for d in delta]
        if self.kind == "adam":
            self.v = [self.b2 * v + (1 - self.b2) * x for v, x in zip(self.v, d2)]
        elif self.kind == "yogi":
            self.v = [v - (1 - self.b2) * x * np.sign(v - x) for v, x in zip(self.v, d2)]
        elif self.kind == "adagrad":
            self.v = [v + x for v, x in zip(self.v, d2)]
        else:
            raise ValueError(self.kind)
        return [g + self.lr * m / (np.sqrt(v) + self.tau) for g, m, v in zip(global_w, self.m, self.v)]
