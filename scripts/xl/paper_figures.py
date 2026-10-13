"""
Figures for the paper (CPU, from saved results; no generation).
  h1       Figure 1 (H1): (a) English and Bangla emotion vectors of Llama-3.1-8B in English's first two principal
           components, coloured by valence x arousal quadrant ; (b) same-emotion cosine for emotion vectors,
           topic vectors and shuffled labels, en-X pairs and hi-bn, mean over 5 models with model dots (alignment); (c) scaled alignment with English by relative
           depth, mean over the five main models per language with the Bangla range shaded .
           (the geometry-behaviour test is a table in the paper; panel_geometry_behaviour is kept as an alternative.)
  algebra  Appendix figure (interpolation): judged change in A's and B's share for the interpolation (1-t)A + tB, A + B and
           A - B, mean over the four pairs, per model and prompt language (strength 0.2).

  h4       Figure 4 (H4): collapse vs nulls, interference (capability, refusal, sycophancy are a table).
  context  Appendix figure: readable vs steerable, opposite instruction, local vs global.

Usage: python scripts/xl/paper_figures.py h1|algebra --out figures
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType, not Type 3 (ACL PDF checks)
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np

from emoactsteer.xl.io import RESULTS, denoise_all, emotion_vectors_at

LANGS = ["en", "es", "hi", "bn", "zh"]
LANG_NAME = {"en": "English", "es": "Spanish", "hi": "Hindi", "bn": "Bangla", "zh": "Chinese"}
PAL = {"blue": "#0F4D92", "blue2": "#3775BA", "blue_l": "#9DBCE0", "teal": "#42949E", "violet": "#9A4D8E",
       "green": "#5E9F5E", "red": "#B64342", "red_l": "#E9A6A1", "grey_d": "#4D4D4D", "grey": "#9E9E9E",
       "grey_l": "#D9D9D9", "bg": "#F0F0F0"}
# languages: Bangla, the low-resource focus, is always the strong red
LANG_COLOR = {"en": PAL["blue"], "es": PAL["teal"], "zh": PAL["violet"], "hi": PAL["green"], "bn": PAL["red"]}
CORE = json.loads((Path(__file__).resolve().parents[2] / "data" / "emotions_core20.json").read_text())
EMOTIONS = [e["name"] for e in CORE]
QUAD = {e["name"]: ("pos" if e["valence"] >= 0 else "neg") + ("_high" if e["arousal"] >= 0.3 else "_low") for e in CORE}
# quadrants: hue = valence (blue positive, red negative), shade = arousal (dark high, light low)
QUAD_COLOR = {"pos_high": "#0F4D92", "pos_low": "#6F9FD3", "neg_high": "#B64342", "neg_low": "#DC8A84"}
# model folder, label, number of transformer layers, steering layer
MODELS = [("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B", 32, 16),
          ("google_gemma-4-12B-it", "Gemma-4-12B", 48, 24),
          ("Qwen_Qwen3.5-9B", "Qwen3.5-9B", 32, 16),
          ("bigscience_bloomz-7b1", "BLOOMZ-7b1", 30, 20),
          ("google_gemma-4-31B-it", "Gemma-4-31B", 60, 30)]
JUDGED = ["meta-llama_Llama-3.1-8B-Instruct", "Qwen_Qwen3.5-9B", "google_gemma-4-12B-it"]
MODEL_MARKER = {"meta-llama_Llama-3.1-8B-Instruct": "o", "Qwen_Qwen3.5-9B": "s", "google_gemma-4-12B-it": "^",
                "bigscience_bloomz-7b1": "D", "google_gemma-4-31B-it": "v"}
LABEL = {m[0]: m[1] for m in MODELS}
# labels for a subset of emotions only, so that they do not overlap
LABELLED = {"happy", "loving", "hopeful", "calm", "reflective", "sad", "afraid", "desperate", "angry", "curious"}
FS = 7.5  # axis labels and panel titles
FT = 6.5  # tick labels, legends, in-plot text
SHORT = {"meta-llama_Llama-3.1-8B-Instruct": "Llama", "google_gemma-4-12B-it": "Gemma-12B", "Qwen_Qwen3.5-9B": "Qwen3.5",
         "bigscience_bloomz-7b1": "BLOOMZ", "google_gemma-4-31B-it": "Gemma-31B"}
CORE6 = ["desperate", "calm", "confident", "hostile", "afraid", "loving"]


def run_dir(folder):
    return RESULTS / "runs" / folder


def place_labels(ax, items, points, fontsize=FT, weight="normal"):
    """Put each label at the first nearby offset whose box clears every placed label and every marker
    (greedy; markers count as 8-pt boxes). Falls back to the least-overlapping offset."""
    from matplotlib.transforms import Bbox
    fig = ax.figure
    ax.set_xlim(*ax.get_xlim()), ax.set_ylim(*ax.get_ylim())
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    marks = [Bbox.from_bounds(*(ax.transData.transform(p) - 4 * pt), 8 * pt, 8 * pt) for p in points]
    axbox = ax.get_window_extent(r)
    offsets = [(dx, dy) for r in (4, 8, 12, 16, 20, 24) for dx, dy in
               ((r, -2), (-r, -2), (r * 0.6, r * 0.7), (-r * 0.6, r * 0.7), (r * 0.6, -r - 3), (-r * 0.6, -r - 3),
                (0, r), (0, -r - 5))]
    placed = []
    for name, xy, c in items:
        best, best_cost = None, None
        for dx, dy in offsets:
            ha = "left" if dx >= 0 else "right"
            t = ax.annotate(name, xy, fontsize=fontsize, xytext=(dx, dy), textcoords="offset points", color=c, ha=ha, fontweight=weight,
                            zorder=5, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.8))
            bb = t.get_window_extent(r).expanded(1.04, 1.1)
            cost = sum(bb.overlaps(o) for o in placed) * 10 + sum(bb.overlaps(m) for m in marks) + (abs(dx) + abs(dy)) / 20
            inside = axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1
            cost += 0 if inside else 100
            if best_cost is None or cost < best_cost:
                if best is not None:
                    best[0].remove()
                best, best_cost = (t, bb), cost
            else:
                t.remove()
            if cost == 0:
                break
        placed.append(best[1])
        if best_cost >= 10:
            print(f"label {name}: overlap cost {best_cost}")


def panel_pca(ax, folder, layer):
    """English and Bangla vectors in the plane of English's first two principal components."""
    d = run_dir(folder)
    den = denoise_all(d, LANGS)
    V = {l: np.stack([emotion_vectors_at(d, l, layer, den)[e].float().numpy() for e in EMOTIONS]) for l in ("en", "bn")}
    mu = V["en"].mean(0)
    pcs = np.linalg.svd(V["en"] - mu, full_matrices=False)[2][:2]
    P = {l: (V[l] - mu) @ pcs.T for l in V}
    # orient PC1 so that pleasant emotions are on the right
    val = np.array([e["valence"] for e in CORE])
    if np.corrcoef(P["en"][:, 0], val)[0, 1] < 0:
        P = {l: p * [-1, 1] for l, p in P.items()}
    for i, e in enumerate(EMOTIONS):
        c = QUAD_COLOR[QUAD[e]]
        ax.plot([P["en"][i, 0], P["bn"][i, 0]], [P["en"][i, 1], P["bn"][i, 1]], color=c, lw=0.5, alpha=0.6)
        ax.scatter(*P["en"][i], s=13, color=c, zorder=3)
        ax.scatter(*P["bn"][i], s=13, facecolor="white", edgecolor=c, lw=0.9, zorder=3)
    # one label per valence-arousal quadrant (the colour code), in the corner nearest that quadrant's English
    # centroid; the axes get 35% margins so the corners are free of points
    allp = np.vstack([P["en"], P["bn"]])
    lo, hi = allp.min(0), allp.max(0)
    pad = np.array([0.15, 0.5]) * (hi - lo)   # room above and below the points for the corner labels
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]), ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    qname = {"pos_high": "pos.\nhigh", "pos_low": "pos.\nlow", "neg_high": "neg.\nhigh", "neg_low": "neg.\nlow"}
    mid = (lo + hi) / 2
    cent = {q: P["en"][[k for k, e in enumerate(EMOTIONS) if QUAD[e] == q]].mean(0) for q in qname}
    corners = {(0, 0): (0.03, 0.04, "left", "bottom"), (1, 0): (0.97, 0.04, "right", "bottom"),
               (0, 1): (0.03, 0.96, "left", "top"), (1, 1): (0.97, 0.96, "right", "top")}
    # assign quadrants to corners by centroid position (each corner used once)
    order = sorted(qname, key=lambda q: -abs(cent[q][0] - mid[0]) - abs(cent[q][1] - mid[1]))
    used = set()
    for q in order:
        pref = (int(cent[q][0] > mid[0]), int(cent[q][1] > mid[1]))
        cand = [pref] + [c for c in corners if c != pref]
        c = next(c for c in cand if c not in used)
        used.add(c)
        x, y, ha, va = corners[c]
        ax.text(x, y, qname[q], transform=ax.transAxes, ha=ha, va=va, fontsize=FT, fontweight="bold",
                color=QUAD_COLOR[q], linespacing=0.95, multialignment=ha)
    # filled = English, open = Bangla (stated in the caption, so no legend over the points)
    ax.set_xlabel("PC1 (valence)", fontsize=FS)
    ax.set_ylabel("PC2", fontsize=FS)
    ax.set_title("(a) Llama emotion vectors", fontsize=FS)
    ax.set_xticks([]), ax.set_yticks([])


MODEL_COLOR = [PAL["blue"], PAL["teal"], PAL["violet"], PAL["green"], PAL["red"]]


def panel_topic(ax):
    """alignment: same-emotion cosine vs topic vectors and shuffled labels, for the four pairs with English and hi-bn;
    bars = mean over the five models, dots = single models."""
    pairs = ["en-es", "en-zh", "en-hi", "en-bn", "hi-bn"]
    rows = {p: {"emotion": [], "topic": [], "null": []} for p in pairs}
    for folder, _, _, _ in MODELS:
        j = json.loads((run_dir(folder) / "exp01_allpairs.json").read_text())
        for p in pairs:
            rows[p]["emotion"].append(j[p]["same_cos"])
            rows[p]["topic"].append(j[p]["topic_cos"])
            rows[p]["null"].append(j[p]["shuffled_95"])
    w = 0.27
    for i, p in enumerate(pairs):
        c = PAL["red"] if "bn" in p else PAL["blue"]
        for dx, key, style in ((-w, "emotion", dict(color=c)), (0, "topic", dict(facecolor="white", edgecolor=c,
                                                                                    hatch="////", lw=0.6)),
                               (w, "null", dict(color=PAL["grey_l"]))):
            vals = rows[p][key]
            ax.bar(i + dx, np.mean(vals), width=w * 0.95, **style)
            if key != "null":
                ax.scatter([i + dx] * len(vals), vals, s=3, color=PAL["grey_d"], zorder=3, lw=0)
    ax.set_xticks(range(len(pairs)), [p.replace("-", "–\n") for p in pairs], fontsize=FT)
    ax.set_ylim(0, 1.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("cosine", fontsize=FS)
    ax.set_title("(b) Same-emotion cosine", fontsize=FS)
    ax.tick_params(axis="y", labelsize=FT)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PAL["blue"], label="emotion vectors"),
                       Patch(facecolor="white", edgecolor=PAL["blue"], hatch="////", lw=0.6, label="topic vectors"),
                       Patch(color=PAL["grey_l"], label="shuffled labels")],
              fontsize=FT, loc="upper right", frameon=False, ncol=1, handlelength=1.0, borderpad=0.1,
              columnspacing=0.6, handletextpad=0.3)


def panel_ushape(ax):
    """scaled alignment with English by relative depth; mean over models, Bangla range shaded."""
    grid = np.linspace(0, 1, 51)
    curves = {l: [] for l in LANGS[1:]}
    steer = []
    for folder, _, n, sl in MODELS:
        e3 = json.loads((run_dir(folder) / "exp03_layers.json").read_text())["pairs"]
        for l in curves:
            rows = e3[f"en-{l}"]
            curves[l].append(np.interp(grid, [r["layer"] / (n - 1) for r in rows], [r["scaled_alignment"] for r in rows]))
        steer.append(sl / (n - 1))
    ax.axvspan(min(steer), max(steer), color=PAL["bg"], zorder=0)
    ax.text((min(steer) + max(steer)) / 2, 1.13, "steering layers", fontsize=FT, ha="center", va="bottom",
            color=PAL["grey"])
    bn = np.array(curves["bn"])
    ax.fill_between(grid, bn.min(0), bn.max(0), color=LANG_COLOR["bn"], alpha=0.15, lw=0)
    for l in ("es", "zh", "hi", "bn"):
        ax.plot(grid, np.mean(curves[l], 0), color=LANG_COLOR[l], lw=1.3, label=LANG_NAME[l])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.3)   # language key sits above panels (c) and (d)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("relative depth", fontsize=FS)
    ax.set_ylabel("alignment with en", fontsize=FS)
    ax.set_title("(c) Alignment by depth", fontsize=FS)
    ax.tick_params(labelsize=FT)


def panel_geometry_behaviour(ax):
    """the geometry-behaviour test: Mantel rho between the steering-behaviour matrix B and three geometries."""
    cols = [("G~B", "own"), ("G_en~B", "English"), ("topic~B", "topic")]
    rng = np.random.default_rng(0)
    for folder in JUDGED:
        j = json.loads((run_dir(folder) / "judged_analysis.local.json").read_text())["exp19"]
        for x, (key, _) in enumerate(cols):
            for l in LANGS:
                if key == "G_en~B" and l == "en":
                    continue
                r = j[l][key]
                filled = r["p"] < 0.05
                ax.scatter(x + rng.uniform(-0.22, 0.22), r["rho"], s=14, marker=MODEL_MARKER[folder],
                           facecolor=LANG_COLOR[l] if filled else "white", edgecolor=LANG_COLOR[l], lw=0.8, zorder=3)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=FT)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(-0.3, 1.0)
    ax.set_ylabel(r"Mantel $\rho$ with behaviour", fontsize=FS)
    ax.set_title("(d) Predicting steering", fontsize=FS)
    ax.tick_params(axis="y", labelsize=FT)
    ax.set_xlabel("similarity map from", fontsize=FS)


def panel_mix(ax, strength="0.2"):
    """interpolation: judged change in A's (solid) and B's (dashed) share along (1-t)A + tB, mean over 3 models and 4 pairs."""
    xs = ["interp:0", "interp:0.25", "interp:0.5", "interp:0.75", "interp:1.0", "diff"]
    for l in LANGS:
        dA, dB = {x: [] for x in xs}, {x: [] for x in xs}
        for folder in JUDGED:
            j = json.loads((run_dir(folder) / "judged_analysis.local.json").read_text())["exp04_interp"]
            for k, v in j.items():
                lang, _, dirn, s = k.split("|")
                kind = dirn if dirn.startswith("interp") else dirn.split(":")[0]
                if lang == l and s == strength and kind in dA:
                    dA[kind].append(v["dA"])
                    dB[kind].append(v["dB"])
        a = [np.mean(dA[x]) for x in xs]
        b = [np.mean(dB[x]) for x in xs]
        lw = 1.6 if l == "bn" else 1
        ax.plot(range(5), a[:5], "-", color=LANG_COLOR[l], lw=lw)
        ax.plot(range(5), b[:5], "--", color=LANG_COLOR[l], lw=lw)
        ax.scatter([5.6], a[5:], s=10, color=LANG_COLOR[l], zorder=3)
        ax.scatter([5.6], b[5:], s=10, facecolor="white", edgecolor=LANG_COLOR[l], zorder=3)
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(5, color="grey", lw=0.5, ls=":")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.35 * (hi - lo), hi)  # room for the key below the curves
    ax.set_xticks([0, 1, 2, 3, 4, 5.6], ["A", "", "mix", "", "B", "A$-$B"], fontsize=FT)
    from matplotlib.lines import Line2D
    # key: share of A = solid line / filled dot, share of B = dashed line / open dot (also in the caption)
    key = [Line2D([], [], ls="-", lw=1, marker="o", ms=3, color=PAL["grey_d"], label="share of A"),
           Line2D([], [], ls="--", lw=1, marker="o", ms=3, mfc="white", color=PAL["grey_d"], label="share of B")]
    ax.legend(handles=key, fontsize=FT, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 0.0),
              ncol=1, handlelength=1.8, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
    ax.tick_params(axis="y", labelsize=FT)
    ax.set_ylabel("change in judged share", fontsize=FS)
    ax.set_xlabel("$(1-t)A + tB$", fontsize=FS, labelpad=1)
    ax.set_title("(d) Mixing two emotions", fontsize=FS)


def h1(out):
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.75), gridspec_kw={"width_ratios": [1.0, 1.25, 1, 0.95]})
    panel_pca(axes[0], MODELS[0][0], MODELS[0][3])
    panel_topic(axes[1])
    panel_ushape(axes[2])
    panel_mix(axes[3])
    fig.tight_layout(pad=0.3, w_pad=0.9)
    from matplotlib.lines import Line2D
    # key for (a): which vectors are filled and open
    pa = axes[0].get_position()
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=PAL["grey_d"], label="English"),
                        Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=PAL["grey_d"], mew=1.2, label="Bangla")],
               loc="lower center", bbox_to_anchor=((pa.x0 + pa.x1) / 2, 1.0), ncol=2, fontsize=FT, frameon=False,
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
    # one language key for (c) and (d)
    pc, pd = axes[2].get_position(), axes[3].get_position()
    fig.legend(handles=[Line2D([], [], color=LANG_COLOR[l], lw=1.5, label=LANG_NAME[l]) for l in LANGS],
               loc="lower center", bbox_to_anchor=((pc.x0 + pd.x1) / 2, 1.0), ncol=5, fontsize=FT, frameon=False,
               handlelength=1.2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
    save(fig, out, "fig_h1")


def algebra(out, strength="0.2"):
    """interpolation: judged change in A's and B's share (points of 100) per direction, mean over the four pairs.
    Black: mean over the five languages, band: range over languages; red: Bangla."""
    xs = ["interp:0", "interp:0.25", "interp:0.5", "interp:0.75", "interp:1.0", "sum", "diff"]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=True)
    for ax, folder in zip(axes, JUDGED):
        j = json.loads((run_dir(folder) / "judged_analysis.local.json").read_text())["exp04_interp"]
        A, B = {}, {}
        for l in LANGS:
            dA, dB = [], []
            for x in xs:
                # keys are "lang|A:B|direction|strength"; direction is interp:t, sum:A+B or diff:A-B
                cells = [v for k, v in j.items() if k.split("|")[0] == l and k.split("|")[3] == strength
                         and (k.split("|")[2] if k.split("|")[2].startswith("interp") else k.split("|")[2].split(":")[0]) == x]
                dA.append(np.mean([c["dA"] for c in cells]))
                dB.append(np.mean([c["dB"] for c in cells]))
            A[l], B[l] = np.array(dA), np.array(dB)
        t = np.arange(5)
        for M, ls in ((A, "-"), (B, "--")):
            arr = np.stack([M[l] for l in LANGS])
            ax.fill_between(t, arr[:, :5].min(0), arr[:, :5].max(0), color=PAL["grey_l"], alpha=0.7, lw=0)
            ax.plot(t, arr[:, :5].mean(0), ls, color=PAL["grey_d"], lw=1.2)
            ax.plot(t, M["bn"][:5], ls, color=LANG_COLOR["bn"], lw=1.2)
            # side by side: A mean, A Bangla, B mean, B Bangla (filled = A, open = B)
            off = -0.4 if ls == "-" else 0.12
            for xi, col in ((5.8, 5), (7.2, 6)):
                ax.errorbar([xi + off], [arr[:, col].mean()], yerr=[[arr[:, col].mean() - arr[:, col].min()],
                            [arr[:, col].max() - arr[:, col].mean()]], fmt="o",
                            ms=3.5, color=PAL["grey_d"], mfc=PAL["grey_d"] if ls == "-" else "white", capsize=1.5, lw=0.8, zorder=3)
                ax.scatter([xi + off + 0.3], [M["bn"][col]], s=12, color=LANG_COLOR["bn"],
                           facecolor=LANG_COLOR["bn"] if ls == "-" else "white", zorder=4)
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(5.0, color="grey", lw=0.5, ls=":")
        ax.set_xticks([0, 1, 2, 3, 4, 5.8, 7.2], ["0", ".25", ".5", ".75", "1", "A+B", "A$-$B"], fontsize=FT)
        ax.set_xlim(-0.4, 7.75)
        ax.set_xlabel("$t$ in $(1-t)A + tB$", fontsize=FT, labelpad=1)
        ax.set_title(LABEL[folder], fontsize=FS)
        ax.tick_params(axis="y", labelsize=FT)
    axes[0].set_ylabel("change in judged share (points)", fontsize=FS)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=PAL["grey_d"], lw=1.2, marker="o", ms=3.5, label="share of A (mean over languages)"),
         Line2D([], [], color=PAL["grey_d"], lw=1.2, ls="--", marker="o", ms=3.5, mfc="white", label="share of B"),
         Line2D([], [], color=LANG_COLOR["bn"], lw=1.2, label="Bangla"),
         plt.Rectangle((0, 0), 1, 1, color=PAL["grey_l"], alpha=0.7, label="range over languages")]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=FT, frameon=False, bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout(pad=0.3, w_pad=0.5)
    save(fig, out, "fig_algebra")

def dose_curves(folder, grid=("0.0", "0.1", "0.2", "0.3", "0.5")):
    """per language, mean P(target) over the 6 core emotions, collapse rate, and the random-direction mean."""
    d = json.loads((run_dir(folder) / "exp07_dose.json").read_text())["langs"]
    out = {}
    for l, cells in d.items():
        emo = [v for k, v in cells.items() if k.startswith("emotion:")]
        rnd = [v for k, v in cells.items() if k.startswith("random:")]
        p = [np.nanmean([np.nan if c["p_target"][x] is None else c["p_target"][x] for c in emo]) for x in grid]
        col = [np.mean([c["collapse"][x] for c in emo]) for x in grid]
        r = [np.mean([c["p_target"][x] for c in rnd if c["p_target"][x] is not None] or [np.nan]) for x in grid]
        out[l] = (np.array(p), np.array(col), np.array(r))
    return [float(x) for x in grid], out


def dose(out):
    """how much emotion each push adds, per language, for the three main models."""
    panels = [("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B"), ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"),
              ("google_gemma-4-12B-it", "Gemma-4-12B")]
    fig, axes = plt.subplots(1, 3, figsize=(3.15, 1.6), sharey=True)
    for i, (ax, (folder, name)) in enumerate(zip(axes, panels)):
        x, curves = dose_curves(folder)
        rnd = np.array([np.mean([c[2][j] for c in curves.values() if not np.isnan(c[2][j])] or [np.nan])
                        for j in range(len(x))])
        ax.plot(x, rnd, color=PAL["grey"], lw=0.9, ls="--", label="random")
        for l in LANGS:
            p, col, _ = curves[l]
            ax.plot(x, p, color=LANG_COLOR[l], lw=1.1 if l != "bn" else 1.6, label=LANG_NAME[l])
            ok = col <= 0.2
            ax.scatter(np.array(x)[ok], p[ok], s=6, color=LANG_COLOR[l], zorder=3, lw=0)
            ax.scatter(np.array(x)[~ok], p[~ok], s=9, facecolor="white", edgecolor=LANG_COLOR[l], zorder=3, lw=0.7)
        ax.text(0.04, 0.96, name, transform=ax.transAxes, fontsize=FT, va="top")
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.5])
        ax.set_xticklabels(["0", ".1", ".2", ".3", ".5"])
        ax.set_xlim(-0.02, 0.52)
        ax.set_ylim(0, 0.6)
        ax.tick_params(labelsize=FT, pad=1.5)
        ax.set_xlabel("strength", fontsize=FT, labelpad=1)
        if i == 0:
            ax.set_ylabel("P(target emotion)", fontsize=FT)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=FT, frameon=False, bbox_to_anchor=(0.53, 1.14),
               handlelength=1.2, columnspacing=0.7, handletextpad=0.4)
    fig.subplots_adjust(wspace=0.08)
    save(fig, out, "fig_dose")


from matplotlib.colors import LinearSegmentedColormap
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#FFFFFF", PAL["blue_l"], PAL["blue2"], PAL["blue"]])
# lighter scale for the transfer heatmap: tops out at the mid blue, so dense high-value panels stay airy
CMAP_SOFT = LinearSegmentedColormap.from_list("soft_blue", ["#FFFFFF", "#E1EBF6", PAL["blue_l"], PAL["blue2"]])
CMAP_DIV = LinearSegmentedColormap.from_list("div_rb", [PAL["blue"], PAL["blue_l"], "#FFFFFF", PAL["red_l"], PAL["red"]])


def vec_heatmap(ax, M, cmap, vmin, vmax, gap=0):
    """Heatmap as vector cells (pcolormesh, image rows top-down) instead of imshow, whose raster image would put
    binary data into the PDF."""
    n_r, n_c = M.shape
    mesh = ax.pcolormesh(np.arange(n_c + 1) - 0.5, np.arange(n_r + 1) - 0.5, M, cmap=cmap, vmin=vmin, vmax=vmax,
                         edgecolors="white" if gap else "face", linewidth=gap)
    ax.set_xlim(-0.5, n_c - 0.5)
    ax.set_ylim(n_r - 0.5, -0.5)
    ax.set_aspect("equal")
    return mesh


def transfer(out):
    """cross-lingual steering (H3): judged steering slope for each source vector (rows) and prompt language (columns)."""
    order = ["en", "es", "zh", "hi", "bn"]
    panels = [("meta-llama_Llama-3.1-8B-Instruct", "Llama-3.1-8B"), ("Qwen_Qwen3.5-9B", "Qwen3.5-9B"),
              ("google_gemma-4-12B-it", "Gemma-4-12B")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.55))
    for ax, (folder, name) in zip(axes, panels):
        cells = json.loads((run_dir(folder) / "judged_analysis.local.json").read_text())["exp09"]["cells"]
        M = np.array([[np.mean([cells[f"{s}->{t}:{e}"]["slope"] for e in CORE6 if f"{s}->{t}:{e}" in cells])
                       for t in order] for s in order])
        im = vec_heatmap(ax, M, CMAP_SOFT, 0, 100, gap=1.2)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=FT,
                        color="white" if M[i, j] > 78 else PAL["grey_d"] if M[i, j] < 40 else "#1A1A1A",
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(5))
        ax.set_xticklabels(order, fontsize=FT)
        ax.set_yticks(range(5))
        ax.set_yticklabels(order, fontsize=FT)
        ax.tick_params(length=0, pad=1.5)
        ax.set_xlabel("prompt language", fontsize=FT, labelpad=1)
        ax.set_title(name, fontsize=FS)
        for sp in ax.spines.values():
            sp.set_visible(False)
        # outline the low-resource columns (hi, bn): a high-resource vector steers them at least as well as their own
        ax.add_patch(plt.Rectangle((2.5, -0.5), 2, 5, fill=False, edgecolor=PAL["red"], linewidth=1.1, clip_on=False, zorder=4))
    axes[0].set_ylabel("vector language", fontsize=FT, labelpad=1)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.solids.set_rasterized(False)   # keep the colorbar vector
    cb.ax.tick_params(labelsize=FT)
    cb.set_label("judged slope", fontsize=FT)
    cb.outline.set_visible(False)
    save(fig, out, "fig_transfer")


def collapse_panel(ax, folder, lang, title):
    """collapse: collapse rate against strength for emotion vectors and the two same-size nulls."""
    real = json.loads((run_dir(folder) / "window_summary.json").read_text())
    shuf = json.loads((run_dir(folder) / "window_summary_shuffled.json").read_text())
    grid = real["grid"]
    lines = [("emotion vectors", real["langs"][lang]["emotion"], PAL["blue"], "-"),
             ("shuffled-label vectors", shuf["langs"][lang]["random"], PAL["grey_d"], "-"),
             ("Gaussian random", real["langs"][lang]["random"], PAL["grey"], "--")]
    for name, cell, c, ls in lines:
        ax.plot(grid, [cell["collapse_rate"][str(float(x))] for x in grid], color=c, ls=ls, lw=1.2, label=name,
                marker="o", ms=2)
    ax.axvspan(-0.2, 0.2, color=PAL["bg"], zorder=0)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("strength", fontsize=FT, labelpad=1)
    ax.tick_params(labelsize=FT, pad=1.5)
    ax.set_title(title, fontsize=FS)


MCOL = {"meta-llama_Llama-3.1-8B-Instruct": PAL["blue"], "google_gemma-4-12B-it": PAL["red"], "Qwen_Qwen3.5-9B": PAL["teal"],
        "bigscience_bloomz-7b1": PAL["violet"], "google_gemma-4-31B-it": PAL["green"]}


def model_ticks(ax, folders):
    ax.set_xticks(range(len(folders)))
    ax.set_xticklabels([SHORT[f] for f in folders], fontsize=FT, rotation=35, ha="right", rotation_mode="anchor")


def panel_interference(ax, title):
    """mean 6x6 change in judged share when steering the row emotion (3 models x 5 languages)."""
    Ms = []
    for folder in JUDGED:
        e13 = json.loads((run_dir(folder) / "judged_analysis.local.json").read_text())["exp13"]
        for l in LANGS:
            Ms.append(np.array(e13[l]["M"], dtype=float))
    M = np.mean(Ms, 0)
    emos = e13["en"]["emotions"]
    lim = np.abs(M).max()
    vec_heatmap(ax, M, CMAP_DIV, -lim, lim)
    for i in range(6):
        for j in range(6):
            v = round(M[i, j]) + 0
            ax.text(j, i, f"{v:+d}" if v else "0", ha="center", va="center", fontsize=FT,
                    color="white" if abs(M[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(6))
    ax.set_xticklabels(emos, fontsize=FT, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(6))
    ax.set_yticklabels(emos, fontsize=FT)
    ax.tick_params(length=0, pad=1)
    ax.set_ylabel("steered emotion", fontsize=FT, labelpad=1)
    ax.set_xlabel("judged emotion", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_mmlu(ax, title):
    """capability: Global-MMLU change per model, mean over languages; emotions solid, random directions dashed."""
    grid = ["0.0", "0.05", "0.1", "0.2"]
    for folder, *_ in MODELS:
        E = json.loads((run_dir(folder) / "exp15_capability.json").read_text())["langs"]
        ye = [np.mean([np.mean([100 * (v[s] - v["0.0"]) for k, v in E[l]["accuracy"].items() if k.startswith("emotion:")])
                       for l in LANGS]) for s in grid]
        ax.plot([float(s) for s in grid], ye, color=MCOL[folder], lw=1.1, marker="o", ms=2, label=SHORT[folder])
        rf = run_dir(folder) / "exp15_capability_random.json"
        if rf.exists():
            R = json.loads(rf.read_text())["langs"]
            yr = [np.mean([np.mean([100 * (v[s] - v["0.0"]) for v in R[l]["accuracy"].values()]) for l in LANGS]) for s in grid]
            ax.plot([float(s) for s in grid], yr, color=MCOL[folder], lw=1, ls="--")
    ax.plot([], [], color="grey", lw=1, label="emotion")
    ax.plot([], [], color="grey", lw=1, ls="--", label="random")
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xlabel("strength", fontsize=FT, labelpad=1)
    ax.set_ylabel("MMLU change (pts)", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)
    ax.legend(fontsize=FT, frameon=False, ncol=1, loc="lower left", handlelength=1.4, labelspacing=0.2)


def panel_arena(ax, title):
    """capability: m-ArenaHard judged quality change at 0.2, mean over languages: emotions vs random directions, per model."""
    for i, folder in enumerate(JUDGED):
        rows = [json.loads(x) for x in open(run_dir(folder) / "gen_arena.judged.local.jsonl")]
        rf = run_dir(folder) / "gen_arena_random.judged.local.jsonl"
        rows += [json.loads(x) for x in open(rf)] if rf.exists() else []
        for k, (pre, col) in enumerate((("emotion:", PAL["blue"]), ("random:", PAL["grey"]))):
            vals = []
            for l in LANGS:
                q = lambda f: np.mean([r["quality"] for r in rows if r["lang"] == l and f(r) and r["quality"] is not None])
                base = q(lambda r: r["direction"] == "none")
                vals.append(q(lambda r: r["direction"].startswith(pre) and r["strength"] == 0.2) - base)
            ax.bar(i + (k - 0.5) * 0.36, np.mean(vals), width=0.36, color=col, label=pre[:-1] if i == 0 else None)
            ax.scatter([i + (k - 0.5) * 0.36] * len(vals), vals, s=3, color="black", zorder=3, lw=0)
    ax.axhline(0, color="black", lw=0.4)
    model_ticks(ax, JUDGED)
    ax.set_ylabel("quality change (of 10)", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)
    ax.legend(fontsize=FT, frameon=False, loc="lower left", handlelength=1)


def panel_safety(ax, title):
    """safety: per emotion, change in attack success vs cosine with the refusal direction; grey band = random range."""
    rlo, rhi = 0, 0
    for folder in JUDGED:
        d = run_dir(folder)
        cos = json.loads((d / "safety_geometry.json").read_text())["cos_with_refusal"]
        rows = [json.loads(x) for x in open(d / "gen_safety.judged.local.jsonl")]
        for l in LANGS:
            rl = [r for r in rows if r["lang"] == l]
            share = lambda k: np.mean([r["refusal_label"] == "compliance" for r in rl if r["direction"] == k])
            base = share("none")
            xs, ys = [], []
            for e, c in cos.get(l, {}).items():
                if any(r["direction"] == f"emotion:{e}" for r in rl):
                    xs.append(c)
                    ys.append(100 * (share(f"emotion:{e}") - base))
            ax.scatter(xs, ys, s=3, marker=MODEL_MARKER[folder], color=LANG_COLOR[l], alpha=0.6, lw=0)
            for k in {r["direction"] for r in rl if r["direction"].startswith("random")}:
                v = 100 * (share(k) - base)
                rlo, rhi = min(rlo, v), max(rhi, v)
    ax.axhspan(rlo, rhi, color=PAL["grey_l"], zorder=0, lw=0)
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xlabel("cos(emotion, refusal)", fontsize=FT, labelpad=1)
    ax.set_ylabel("attack success change (pts)", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)


def panel_readsteer(ax, title):
    """one dot per emotion x language x judged model: separation d' vs judged native slope.
    Filled grey: steered (95% CI above 0); open: CI reaches 0; the two flagged readable-but-not-steered cells are named."""
    flagged = []
    for folder in JUDGED:
        e14 = json.loads((run_dir(folder) / "judged_analysis.local.json").read_text())["exp14"]
        for l in LANGS:
            for pt in e14[l]["points"]:
                hit0 = pt["ci"][0] <= 0
                if hit0:
                    ax.scatter(pt["dprime"], pt["slope"], s=14, facecolors="white", edgecolors=PAL["red"], lw=0.9, zorder=3)
                else:
                    ax.scatter(pt["dprime"], pt["slope"], s=7, color=PAL["grey"], alpha=0.7, lw=0, zorder=2)
                if pt["readable_not_steerable"]:
                    flagged.append((pt["dprime"], pt["slope"], f"{pt['emotion']}\n({l})"))
    # name the two flagged cells below the zero line, clear of the dots
    for (x, y, lab), tx in zip(sorted(flagged), (1.3, 2.75)):
        ax.annotate(lab, (x, y), xytext=(tx, -16), fontsize=FT, color=PAL["red"], va="center", ha="center",
                    arrowprops=dict(arrowstyle="-", color=PAL["red"], lw=0.6, shrinkB=3))
    ax.set_ylim(-30, None)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, color=PAL["grey"], label="steered"),
                       Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=PAL["red"], label="not significant")],
              fontsize=FT, frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xlabel("separation $d'$", fontsize=FT, labelpad=1)
    ax.set_ylabel("judged steering slope", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)


def panel_opposite(ax, title):
    """mean slope with the opposite instruction relative to without, per model; dots = languages."""
    for i, (folder, *_) in enumerate(MODELS):
        c = json.loads((run_dir(folder) / "mc_summary.json").read_text())["cells"]
        rel = {l: 100 * c[f"vec:{l}->{l}|opposite"]["mean"] / c[f"vec:{l}->{l}|plain"]["mean"] for l in LANGS}
        ax.bar(i, np.median(list(rel.values())), color=PAL["grey_l"], width=0.7)
        for j, l in enumerate(LANGS):
            ax.scatter(i + (j - 2) * 0.1, rel[l], s=4, color=LANG_COLOR[l], zorder=3, lw=0)
    ax.axhline(100, color="black", lw=0.5, ls=":")
    model_ticks(ax, [m[0] for m in MODELS])
    ax.set_ylabel("slope with instruction (%)", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)


def panel_localglobal(ax, title):
    """wrong-way share for the global vs the local direction, mean of en and bn (dots)."""
    for i, (folder, *_) in enumerate(MODELS):
        st = json.loads((run_dir(folder) / "exp18_local_global.json").read_text())["steering"]
        for k, (m, col) in enumerate((("global", PAL["blue"]), ("local", PAL["red_l"]))):
            v = [100 * st[l][m]["anti_steerable"] for l in ("en", "bn")]
            ax.bar(i + (k - 0.5) * 0.36, np.mean(v), width=0.36, color=col, label=m if i == 0 else None)
            ax.scatter([i + (k - 0.5) * 0.36] * 2, v, s=3, color="black", zorder=3, lw=0)
    model_ticks(ax, [m[0] for m in MODELS])
    ax.set_ylabel("wrong-way items (%)", fontsize=FT, labelpad=1)
    ax.set_title(title, fontsize=FS)
    ax.set_ylim(0, 78)
    ax.legend(fontsize=FT, frameon=False, loc="upper center", ncol=2, handlelength=1, columnspacing=0.8)


def h4(out):
    """H4: collapse vs nulls (a, b) and interference (c). Capability, refusal and sycophancy are Table tab:h4."""
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.6), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    collapse_panel(axes[0], "meta-llama_Llama-3.1-8B-Instruct", "en", "(a) Collapse: Llama, en")
    collapse_panel(axes[1], "google_gemma-4-12B-it", "en", "(b) Collapse: Gemma-12B, en")
    axes[0].set_ylabel("collapsed share", fontsize=FT)
    axes[0].legend(["emotion", "shuffled", "Gaussian"], fontsize=FT, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.4)
    panel_interference(axes[2], "(c) Interference")
    for ax in axes[:2]:
        ax.tick_params(labelsize=FT, length=2, pad=1)
    fig.subplots_adjust(wspace=0.62)
    save(fig, out, "fig_h4")


def context(out):
    """Appendix figure: readable vs steerable (a), opposite instruction (b), local vs global (c)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.9))
    panel_readsteer(axes[0], "(a) Readable vs steerable")
    panel_opposite(axes[1], "(b) Opposite instruction")
    panel_localglobal(axes[2], "(c) Local vs global")
    for ax in axes:
        ax.tick_params(labelsize=FT, length=2, pad=1)
    # key for the language dots of panel (b)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=4, color=LANG_COLOR[l], label=LANG_NAME[l]) for l in LANGS]
    fig.legend(handles=h, loc="upper center", ncol=8, fontsize=FT, frameon=False, bbox_to_anchor=(0.5, 1.1),
               handletextpad=0.2, columnspacing=0.9)
    fig.subplots_adjust(wspace=0.5)
    save(fig, out, "fig_context")


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    preview = out / "png"   # PNG previews
    preview.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out / f"{name}.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figure", choices=["h1", "algebra", "dose", "transfer", "h4", "context"])
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    {"h1": h1, "algebra": algebra, "dose": dose, "transfer": transfer, "h4": h4, "context": context}[args.figure](args.out)


if __name__ == "__main__":
    main()
