"""Synthetic checks for emoactsteer.xl.geometry (no model needed)."""

import numpy as np
import pytest
import torch

from emoactsteer.xl import geometry as G
from emoactsteer.xl.core import collapse_info, script_shares


def synthetic(n_per=20, d=64, k=4, shared=True, noise=0.5, seed=0):
    """Two 'languages' whose label means share directions (shared=True) or not."""
    g = torch.Generator().manual_seed(seed)
    dirs_a = torch.randn(k, d, generator=g)
    dirs_b = dirs_a.clone() if shared else torch.randn(k, d, generator=g)
    labels = [f"e{i}" for i in range(k) for _ in range(n_per)]
    acts_a = torch.cat([dirs_a[i] + noise * torch.randn(n_per, d, generator=g) for i in range(k)])
    acts_b = torch.cat([dirs_b[i] + noise * torch.randn(n_per, d, generator=g) + 3.0 for i in range(k)])
    return acts_a, acts_b, labels


def test_shared_directions_align_and_retrieve():
    a, b, lab = synthetic(shared=True)
    keys = sorted(set(lab))
    va, vb = G.label_vectors(a, lab), G.label_vectors(b, lab)
    r = G.retrieval(G.cross_matrix(va, vb, keys))
    assert r["top1_a2b"] == 1.0 and r["same_mean"] > 0.8
    al = G.alignment(a, lab, b, lab, None, None, keys, n_splits=3)
    assert np.mean(al["scaled"]) > 0.8


def test_unrelated_directions_do_not_align():
    a, b, lab = synthetic(shared=False)
    keys = sorted(set(lab))
    va, vb = G.label_vectors(a, lab), G.label_vectors(b, lab)
    assert abs(G.retrieval(G.cross_matrix(va, vb, keys))["same_mean"]) < 0.5


def test_shuffled_labels_kill_the_signal():
    a, b, lab = synthetic(shared=True)
    keys = sorted(set(lab))
    sa = G.label_vectors(a, G.shuffled_labels(lab, 1), None, keys)
    sb = G.label_vectors(b, G.shuffled_labels(lab, 2), None, keys)
    assert G.retrieval(G.cross_matrix(sa, sb, keys))["same_mean"] < 0.5


def test_analogy_on_shared_space():
    a, b, lab = synthetic(shared=True)
    keys = sorted(set(lab))
    assert G.analogy_accuracy(G.label_vectors(a, lab), G.label_vectors(b, lab), keys)["accuracy"] == 1.0


def test_coherence_metrics_drop_with_noise():
    clean, _, lab = synthetic(noise=0.3)
    noisy, _, _ = synthetic(noise=3.0)
    vc, vn = G.label_vectors(clean, lab), G.label_vectors(noisy, lab)
    assert np.mean(list(G.directional_agreement(clean, lab, vc).values())) > \
        np.mean(list(G.directional_agreement(noisy, lab, vn).values()))
    assert np.mean(list(G.dprime(clean, lab, vc).values())) > np.mean(list(G.dprime(noisy, lab, vn).values()))
    curve = G.stability_curve(clean, lab, None, sorted(set(lab)), sizes=(2, 5))
    assert set(curve) == {2, 5} and curve[5] >= curve[2] - 0.05


def test_linear_vs_mlp_runs():
    a, _, lab = synthetic(n_per=10, noise=0.3)
    r = G.linear_vs_mlp(a, lab, folds=3)
    assert r["linear"] > 0.9 and "gap" in r


def test_knn_direction_points_to_target():
    a, _, lab = synthetic(noise=0.1)
    v = G.label_vectors(a, lab)["e1"]
    local = G.knn_direction(a[0], a, lab, "e1", k=5)
    assert G.cos(local, v) > 0.5


def test_stats_helpers():
    assert G.slope([0, 1, 2], [1, 3, 5]) == pytest.approx(2.0)
    lo, hi = G.bootstrap_ci([1, 2, 3, 4, 5])
    assert lo < 3 < hi
    assert G.permutation_p([0, 0, 0, 0], [5, 5, 5, 5], n_perm=500) < 0.05
    adj = G.holm({"a": 0.01, "b": 0.04})
    assert adj["a"] == pytest.approx(0.02) and adj["b"] == pytest.approx(0.04)


def test_script_detection():
    assert script_shares("hello")["latin"] == 1.0
    assert collapse_info("আমি বাড়ি যাই", "bn")["collapsed"] is False
    c = collapse_info("我们今天去学校", "bn")
    assert c["collapsed"] and c["dominant"] == "han"
