"""
Vector construction and geometry metrics for the cross-lingual (xl) experiments.

Vectors (Anthropic method): mean activation of a label's texts minus the mean over
all texts, with the top neutral-text principal components (50% of variance)
projected out, unit length. The same function builds emotion vectors, topic
vectors (the non-emotion baseline) and shuffled-label vectors (the null).
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def unit(v: torch.Tensor) -> torch.Tensor:
    return F.normalize(v.float().flatten(), dim=0)


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def neutral_basis(neutral: Optional[torch.Tensor], var: float = 0.5) -> Optional[torch.Tensor]:
    """Top principal components of neutral activations covering `var` of their variance (d, k)."""
    if neutral is None or len(neutral) < 3:
        return None
    x = neutral.float() - neutral.float().mean(0)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    ratio = (s ** 2).cumsum(0) / (s ** 2).sum()
    k = int((ratio < var).sum().item()) + 1
    return vh[:k].T


def label_vectors(acts: torch.Tensor, labels: Sequence[str], basis: Optional[torch.Tensor] = None,
                  keys: Optional[Sequence[str]] = None, center: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    lab = np.array(labels)
    grand = acts.float().mean(0) if center is None else center.float()
    out = {}
    for k in (keys or sorted(set(labels))):
        m = torch.tensor(lab == k)
        if m.sum() == 0:
            continue
        v = acts[m].float().mean(0) - grand
        if basis is not None:
            v = v - basis @ (basis.T @ v)
        out[k] = unit(v)
    return out


def shuffled_labels(labels: Sequence[str], seed: int = 0) -> List[str]:
    rng = np.random.default_rng(seed)
    return list(rng.permutation(np.array(labels)))


# ---------------------------------------------------------------------------
# Cross-language comparison
# ---------------------------------------------------------------------------

def cross_matrix(va: Dict[str, torch.Tensor], vb: Dict[str, torch.Tensor], keys: Sequence[str]) -> np.ndarray:
    return np.array([[cos(va[a], vb[b]) for b in keys] for a in keys])


def retrieval(m: np.ndarray) -> dict:
    """Same-label cosine, margin over the best other label, top-1 retrieval both ways."""
    n = len(m)
    diag = np.diag(m)
    off = m.copy()
    np.fill_diagonal(off, -np.inf)
    margin = diag - off.max(1)
    return {"same_mean": float(diag.mean()),
            "diff_mean": float(m[~np.eye(n, dtype=bool)].mean()),
            "margin_mean": float(margin.mean()),
            "top1_a2b": float((m.argmax(1) == np.arange(n)).mean()),
            "top1_b2a": float((m.argmax(0) == np.arange(n)).mean()),
            "per_label_same": diag.tolist(), "per_label_margin": margin.tolist()}


def split_half_vectors(acts, labels, basis, keys, seed):
    """Label vectors from two random halves of each label's texts (None if a label has < 2 texts)."""
    rng = np.random.default_rng(seed)
    lab = np.array(labels)
    ia, ib = [], []
    for k in keys:
        idx = np.where(lab == k)[0]
        if len(idx) < 2:
            return None, None
        idx = rng.permutation(idx)
        ia += list(idx[: len(idx) // 2])
        ib += list(idx[len(idx) // 2:])
    center = acts.float().mean(0)  # both halves share the same centre
    return (label_vectors(acts[ia], list(lab[ia]), basis, keys, center),
            label_vectors(acts[ib], list(lab[ib]), basis, keys, center))


def alignment(acts_a, labels_a, acts_b, labels_b, basis_a, basis_b, keys, n_splits: int = 5) -> dict:
    """
    Alignment of each label across two languages, scaled between
    0 (no more alike than two different labels) and 1 (as alike as two halves of one language).
    Falls back to unscaled cosines when a label has fewer than 2 texts.
    """
    va = label_vectors(acts_a, labels_a, basis_a, keys)
    vb = label_vectors(acts_b, labels_b, basis_b, keys)
    m = cross_matrix(va, vb, keys)
    n = len(keys)
    floor = (m.sum(1) - np.diag(m)) / (n - 1)
    ceilings = []
    for s in range(n_splits):
        for acts, labels, basis in ((acts_a, labels_a, basis_a), (acts_b, labels_b, basis_b)):
            h1, h2 = split_half_vectors(acts, labels, basis, keys, seed=s)
            if h1 is None:
                ceilings = None
                break
            ceilings.append([cos(h1[k], h2[k]) for k in keys])
        if ceilings is None:
            break
    out = {"same": np.diag(m).tolist(), "floor": floor.tolist()}
    if ceilings:
        ceil = np.mean(ceilings, 0)
        out["ceiling"] = ceil.tolist()
        gap = ceil - floor
        # undefined when two halves of one language agree no better than different emotions (too few stories)
        out["scaled"] = [float((d - f) / g) if g > 0.05 else float("nan") for d, f, g in zip(np.diag(m), floor, gap)]
    return out


def analogy_accuracy(va: Dict[str, torch.Tensor], vb: Dict[str, torch.Tensor], keys: Sequence[str]) -> dict:
    """(a[x] - a[y] + b[y]) nearest b vector == b[x]? over all ordered pairs x != y."""
    hits, total = 0, 0
    for x, y in itertools.permutations(keys, 2):
        q = va[x] - va[y] + vb[y]
        sims = {k: cos(q, vb[k]) for k in keys if k != y}
        hits += max(sims, key=sims.get) == x
        total += 1
    return {"accuracy": hits / total, "chance": 1 / (len(keys) - 1), "n_pairs": total}


# ---------------------------------------------------------------------------
# Coherence and linearity
# ---------------------------------------------------------------------------

def directional_agreement(acts, labels, vecs: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Mean cosine between each text's difference from the other labels' mean and its label vector."""
    lab = np.array(labels)
    out = {}
    for k, v in vecs.items():
        m = lab == k
        if m.sum() == 0 or (~m).sum() == 0:
            continue
        rest = acts[torch.tensor(~m)].float().mean(0)
        diffs = acts[torch.tensor(m)].float() - rest
        out[k] = float(F.cosine_similarity(diffs, v.unsqueeze(0).expand_as(diffs), dim=1).mean())
    return out


def dprime(acts, labels, vecs: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Separation of a label's texts from all others along its vector, d' = |mu1-mu0| / pooled sd."""
    lab = np.array(labels)
    out = {}
    for k, v in vecs.items():
        p = (acts.float() @ v).numpy()
        a, b = p[lab == k], p[lab != k]
        if len(a) < 2 or len(b) < 2:
            continue
        sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
        out[k] = float(abs(a.mean() - b.mean()) / sd) if sd > 0 else float("nan")
    return out


def stability_curve(acts, labels, basis, keys, sizes=(2, 5, 10, 20, 40), n_rep: int = 5) -> Dict[int, float]:
    """Mean cosine between label vectors from two disjoint random subsets of n texts per label."""
    lab = np.array(labels)
    counts = min((lab == k).sum() for k in keys)
    out = {}
    for n in sizes:
        if 2 * n > counts:
            continue
        sims = []
        for r in range(n_rep):
            rng = np.random.default_rng(r)
            ia, ib = [], []
            for k in keys:
                idx = rng.permutation(np.where(lab == k)[0])
                ia += list(idx[:n]); ib += list(idx[n:2 * n])
            va = label_vectors(acts[ia], list(lab[ia]), basis, keys)
            vb = label_vectors(acts[ib], list(lab[ib]), basis, keys)
            sims.append(np.mean([cos(va[k], vb[k]) for k in keys]))
        out[n] = float(np.mean(sims))
    return out


def linear_vs_mlp(acts, labels, folds: int = 5, seed: int = 0) -> dict:
    """Cross-validated accuracy of a linear vs a small MLP emotion classifier."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = acts.float().numpy()
    y = np.array(labels)
    min_count = min((y == k).sum() for k in set(y))
    k = min(folds, min_count)
    if k < 2:
        return {"skipped": f"need >= 2 texts per label (have {min_count})"}
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    from sklearn.decomposition import PCA
    k_pca = min(256, x.shape[0] // 2, x.shape[1])
    # PCA inside each fold (no leakage) keeps the two classifiers fast on 4k-dim activations
    lin = make_pipeline(StandardScaler(), PCA(k_pca, random_state=seed), LogisticRegression(max_iter=1000, C=0.1))
    mlp = make_pipeline(StandardScaler(), PCA(k_pca, random_state=seed),
                        MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True, random_state=seed))
    a_lin = cross_val_score(lin, x, y, cv=cv).mean()
    a_mlp = cross_val_score(mlp, x, y, cv=cv).mean()
    return {"linear": float(a_lin), "mlp": float(a_mlp), "gap": float(a_mlp - a_lin), "folds": k, "pca_dims": k_pca,
            "chance": 1 / len(set(y))}


# ---------------------------------------------------------------------------
# Local vs global direction
# ---------------------------------------------------------------------------

def knn_direction(query: torch.Tensor, bank: torch.Tensor, bank_labels: Sequence[str], target: str, k: int) -> torch.Tensor:
    """Unit direction from `query` to the centroid of its k nearest target-label bank activations."""
    lab = np.array(bank_labels)
    tb = bank[torch.tensor(lab == target)].float()
    d = (tb - query.float()).norm(dim=1)
    idx = d.argsort()[: min(k, len(tb))]
    return unit(tb[idx].mean(0) - query.float())


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], stat: Callable = np.mean, n_boot: int = 2000, seed: int = 0) -> list:
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)])
    if len(v) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(v, len(v))) for _ in range(n_boot)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def permutation_p(a: Sequence[float], b: Sequence[float], n_perm: int = 5000, seed: int = 0) -> float:
    """Two-sided permutation test on the difference of means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        hits += abs(pool[: len(a)].mean() - pool[len(a):].mean()) >= obs
    return (hits + 1) / (n_perm + 1)


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(((p, k) for k, p in pvals.items() if not np.isnan(p)))
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])
