"""Shared pieces of Experiment 3: the context encoder, effect-signature geometry and small linear probes."""
import numpy as np

EMB_DIM = 32
TEMPERATURE = 0.1
N_PCS = 10


def make_encoder(in_dim, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.step = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, EMB_DIM))

        def forward(self, x):                       # x: (windows, steps, in_dim)
            return nn.functional.normalize(self.head(self.step(x).mean(dim=1)), dim=1)

    return Encoder()


def embed_windows(encoder, x):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            out.append(encoder(torch.from_numpy(x[i:i + 1024])).numpy())
    return np.concatenate(out) if out else np.zeros((0, EMB_DIM), dtype=np.float32)


def signature_distances(sig):
    """Pairwise RMS distance between effect signatures: sig is (settings, probes, obs_dim)."""
    flat = sig.reshape(len(sig), -1).astype(np.float64)
    sq = (flat ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None] - 2 * flat @ flat.T, 0.0) / flat.shape[1]
    return np.sqrt(d2)


def nearest_neighbour_median(dist):
    d = dist + np.diag(np.full(len(dist), np.inf))
    return float(np.median(d.min(axis=1)))


def effect_basis(sig_fit):
    """PCA of effect signatures fitted on the given settings: (mean, components) with N_PCS components."""
    flat = sig_fit.reshape(len(sig_fit), -1).astype(np.float64)
    mean = flat.mean(axis=0)
    _, _, vt = np.linalg.svd(flat - mean, full_matrices=False)
    return mean, vt[:min(N_PCS, len(vt))]


def effect_scores(sig, basis):
    mean, comps = basis
    return (sig.reshape(len(sig), -1).astype(np.float64) - mean) @ comps.T


def ridge_fit(x, y, lam=1e-2):
    """Ridge regression with intercept on standardised x. Returns a predict function."""
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-8
    xs = (x - mu) / sd
    ymu = y.mean(axis=0)
    w = np.linalg.solve(xs.T @ xs + lam * len(xs) * np.eye(xs.shape[1]), xs.T @ (y - ymu))
    return lambda q: ((q - mu) / sd) @ w + ymu


def r2(pred, target, reference_mean):
    """1 - SSE / SST, with SST taken around the mean of the fitting targets (so a constant guess scores about 0)."""
    sst = ((target - reference_mean) ** 2).sum()
    return float(1 - ((target - pred) ** 2).sum() / sst) if sst > 0 else np.nan


def logistic_fit(x, y, n_classes, lam=1e-3, steps=300):
    """Multinomial logistic regression (L2) on standardised x. Returns a function giving class scores."""
    import torch
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-8
    xt = torch.from_numpy(((x - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    w = torch.zeros(xt.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xt @ w + b, yt) + lam * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    wn, bn = w.detach().numpy(), b.detach().numpy()
    return lambda q: ((q - mu) / sd) @ wn + bn
