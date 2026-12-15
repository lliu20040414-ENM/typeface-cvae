# %% [markdown]
# # Typeface Completion with a Conditional VAE (ENM 5310 final project)
#
# **Research question.** Given *k* reference glyphs of an unseen typeface, how well can a
# Conditional VAE generate the remaining uppercase letters in the same style, and does
# *probabilistic* latent-space learning (CVAE) help compared with an otherwise identical
# *deterministic* conditional encoder–decoder?
#
# Sub-questions answered by the experiments in this notebook:
#
# | Question | Experiment | Where |
# |---|---|---|
# | Does the CVAE beat a deterministic model on unseen fonts? | Exp. 1: Det vs CVAE, 5 seeds each | §12 Table 1 |
# | How much reference information is needed? | Ablation 1: k = 1, 2, 4, 8 (one model, matched subsets) | §13 Fig. 5 |
# | What does β do to accuracy, diversity, collapse? | Ablation 2: β = 0.1, 1, 4 | §13 Figs. 6, 8, 9 |
# | Where and why does it fail? | Failure analysis | §14 |
#
# **How to run in Colab**
# 1. `Runtime → Change runtime type → GPU` (T4 is enough).
# 2. Run the cells top to bottom. Start with `PRESET = "debug"` (≈5–10 min) to check that
#    everything works, then switch to `PRESET = "full"` for the real experiments.
# 3. All data, checkpoints and results are written to Google Drive
#    (`MyDrive/font_cvae/<preset>/`), so if the runtime disconnects you can simply re-run
#    the notebook: finished training runs and evaluations are **skipped automatically**.
#
# The notebook is organised in 15 sections:
# 1 Environment · 2 Data download/preprocessing · 3 Data visualisation · 4 Dataset/DataLoader ·
# 5 Deterministic baseline · 6 CVAE · 7 Losses · 8 Training · 9 Evaluation ·
# 10 Ablations · 11 Multi-seed runs · 12 Statistics · 13 Figures · 14 Failure analysis · 15 Demo

# %% [markdown]
# ## 1. Environment setup
# Choose the preset here. `debug` uses ~50 fonts, 8 short epochs and 2 seeds so the whole
# pipeline runs in minutes; `full` uses ~450 fonts, 50 epochs and seeds 0–4.

# %%
PRESET = "debug"          # <-- change to "full" for the real experiments
USE_DRIVE = True          # save everything to Google Drive when running in Colab

import os, sys, json, math, time, random, re, io, subprocess, itertools, urllib.request
from dataclasses import dataclass, asdict, replace
from concurrent.futures import ThreadPoolExecutor

PRESET = os.environ.get("FONTCVAE_PRESET", PRESET)   # lets a local test override it


def _ensure(module, pip_name=None):
    """Install a package if it is missing (fontTools is not preinstalled on Colab)."""
    try:
        __import__(module)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or module])


_ensure("fontTools", "fonttools")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from scipy import stats

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK_ROOT = "/content/drive/MyDrive/font_cvae"
else:
    WORK_ROOT = os.environ.get("FONTCVAE_ROOT", os.path.abspath("font_cvae_work"))


@dataclass
class Config:
    """Every hyper-parameter of the project lives here, so a run is fully described by it."""
    preset: str = "full"
    # ---- data ----
    n_fonts: int = 450            # target number of accepted fonts (before de-duplication)
    max_candidates: int = 1000    # how many Google Fonts families we try to download
    max_per_group: int = 3        # cap on families sharing a name root (e.g. "Roboto ...")
    max_file_mb: float = 3.0      # skip huge files (mostly CJK fonts without Latin focus)
    img_size: int = 64
    split_seed: int = 1234        # the ONE data split, shared by every experiment
    dedup_mse: float = 0.002      # fonts closer than this (mean pixel MSE) are duplicates
    # ---- episodes ----
    max_refs: int = 8             # tensors are padded to 8 reference slots
    train_k_min: int = 1          # k ~ Uniform{1..8} during training
    train_k_max: int = 8
    eval_ks: tuple = (1, 2, 4, 8)
    eval_episodes_per_font: int = 3
    n_train_eval_fonts: int = 40  # training fonts re-evaluated to measure generalisation gap
    # ---- model ----
    style_dim: int = 256
    latent_dim: int = 32
    # ---- optimisation (identical for every model) ----
    batch_size: int = 128
    epochs: int = 50
    lr: float = 1e-3
    grad_clip: float = 10.0
    # ---- experiments ----
    betas: tuple = (0.1, 1.0, 4.0)
    seeds: tuple = (0, 1, 2, 3, 4)
    n_samples: int = 8            # latent samples per query for diversity / sampled accuracy
    clf_epochs: int = 15
    work_dir: str = ""


PRESETS = {
    "full": Config(preset="full"),
    "debug": Config(preset="debug", n_fonts=48, max_candidates=120, epochs=8, batch_size=32, seeds=(0, 1),
                    clf_epochs=2, eval_episodes_per_font=1, n_train_eval_fonts=8, n_samples=4),
}
CFG = replace(PRESETS[PRESET], work_dir=os.path.join(WORK_ROOT, PRESET),
              **json.loads(os.environ.get("FONTCVAE_OVERRIDES", "{}")))   # optional overrides, e.g. for tests
DIRS = {name: os.path.join(CFG.work_dir, name)
        for name in ["fonts", "data", "runs", "results", "figures"]}
if IN_COLAB:
    DIRS["fonts"] = "/content/font_cache"   # raw font files: fast local disk (only needed once)
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def set_seed(seed: int):
    """Seed every random number generator we use, for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

LETTERS = [chr(ord("A") + i) for i in range(26)]
L2I = {c: i for i, c in enumerate(LETTERS)}

print(f"preset={CFG.preset}  device={DEVICE}  torch={torch.__version__}  work_dir={CFG.work_dir}")

# %% [markdown]
# ## 2. Dataset download and preprocessing
#
# **Source.** The official Google Fonts GitHub repository (`google/fonts`). One GitHub API call
# lists every file; we then download each family's `METADATA.pb` (name, designer, category)
# and one *upright, regular-weight* font file.
#
# **Filtering.** A font is kept only if (i) its character map contains all of A–Z, (ii) every
# glyph renders with ink, and (iii) the glyphs are not mostly identical (that would mean
# "tofu" boxes or a symbol font).
#
# **Rendering / normalisation (per font, not per glyph).**
# * Every glyph is drawn at 200 px with Pillow, cropped to its ink, and placed on a 256×256
#   canvas, then box-downsampled to 64×64 (4× super-sampling = clean anti-aliasing).
# * **Baseline:** every glyph of every font sits on the same row (78 % of the height), so a
#   "Q" tail or "J" descender stays below the baseline as in the real font.
# * **Scale:** one scale factor *per font*, chosen so the tallest letter / deepest descender /
#   widest letter of that font fit inside the canvas. Because the scale is shared by all 26
#   letters, relative widths and proportions (narrow "I" vs wide "W", condensed vs extended
#   fonts) are preserved — only the absolute size is normalised.
# * Glyphs are centred horizontally (side-bearings are not stylistic information we need).
# * Pixels are in [0, 1] with **ink = 1** (white glyph on black), which suits the Bernoulli
#   likelihood used in §7.
#
# **Leakage control (split by family *group*).** Related families share a name root
# ("Roboto", "Roboto Condensed", "Roboto Slab" → group `roboto`). We (1) keep at most 3
# families per group, (2) remove near-pixel-duplicate fonts across the whole dataset, and
# (3) split **groups** 80/10/10 into train/val/test, so no relative of a test font is ever
# seen in training. A nearest-neighbour check in §3 verifies the result.

# %%
GF_TREE_URL = "https://api.github.com/repos/google/fonts/git/trees/main?recursive=1"
GF_RAW = "https://raw.githubusercontent.com/google/fonts/main/"


def http_get(url, retries=3, timeout=60):
    """Download a URL (with retries). A generic User-Agent; no personal data is sent."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "font-cvae-course-project"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def list_candidate_families(cfg):
    """Return [(family_dir, font_filename, size_bytes)] for every Google Fonts family."""
    cache = os.path.join(DIRS["data"], "gf_tree.json")
    if not os.path.exists(cache):
        with open(cache, "wb") as f:
            f.write(http_get(GF_TREE_URL))
    tree = json.load(open(cache))["tree"]
    fams = {}
    for item in tree:
        parts = item["path"].split("/")
        if len(parts) == 3 and parts[0] in ("ofl", "apache", "ufl"):
            fams.setdefault(parts[0] + "/" + parts[1], {})[parts[2]] = item.get("size", 0)
    cands = []
    for d, files in fams.items():
        if "METADATA.pb" not in files:
            continue
        upright = [f for f in files if f.endswith(".ttf") and "italic" not in f.lower()]
        if not upright:
            continue
        regular = [f for f in upright if f.endswith("-Regular.ttf")]
        variable = [f for f in upright if "[" in f]
        pick = (regular or variable or sorted(upright))[0]
        if files[pick] <= cfg.max_file_mb * 1e6:
            cands.append((d, pick, files[pick]))
    cands.sort()
    return cands


def parse_metadata(text):
    """Pull name / designer / category out of a METADATA.pb text-proto file."""
    def field(key):
        m = re.search(rf'^{key}:\s*"(.*)"', text, flags=re.M)
        return m.group(1) if m else ""
    return {"family": field("name"), "designer": field("designer"),
            "category": field("category") or "UNKNOWN"}


def family_group(name):
    """Name root used to keep related families on the same side of the split."""
    tokens = re.findall(r"[a-z0-9]+", name.lower())
    return tokens[0] if tokens else name.lower()


def has_all_uppercase(path):
    try:
        cmap = TTFont(path, lazy=True).getBestCmap() or {}
    except Exception:
        return False
    return all(ord(c) in cmap for c in LETTERS)


def static_instance(path):
    """Variable fonts: freeze them at Regular weight (wght=400) and normal width (wdth=100).

    Done with fontTools' instancer (pure Python) and cached next to the original file.
    Static fonts are returned unchanged."""
    out = path[:-4] + ".static.ttf"
    if os.path.exists(out):
        return out
    tt = TTFont(path)
    if "fvar" not in tt:
        return path
    from fontTools.varLib import instancer
    loc = {}
    for ax in tt["fvar"].axes:
        target = {"wght": 400, "wdth": 100}.get(ax.axisTag, ax.defaultValue)
        loc[ax.axisTag] = min(max(target, ax.minValue), ax.maxValue)
    instancer.instantiateVariableFont(tt, loc, inplace=True)
    tt.save(out)
    return out


def render_font(path, size=64, ss=4, baseline_frac=0.78, margin_frac=0.06):
    """Render A–Z of one font into a (26, size, size) uint8 array (ink = 255), or None."""
    R = size * ss
    try:
        font = ImageFont.truetype(static_instance(path), 200)
    except Exception:
        return None
    crops, tops = [], []
    for ch in LETTERS:
        x0, y0, x1, y1 = font.getbbox(ch, anchor="ls")          # relative to baseline origin
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            return None
        im = Image.new("L", (x1 - x0 + 8, y1 - y0 + 8), 0)
        ImageDraw.Draw(im).text((4 - x0, 4 - y0), ch, fill=255, font=font, anchor="ls")
        a = np.array(im)
        ys, xs = np.nonzero(a > 0)
        if len(xs) == 0:
            return None
        crops.append(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        tops.append(ys.min() - 4 + y0)                            # ink top, baseline = 0
    bottoms = [t + c.shape[0] for c, t in zip(crops, tops)]
    up, down = -min(tops), max(max(bottoms), 1)                  # extent above / below baseline
    m = margin_frac * R
    base = baseline_frac * R
    scale = min((base - m) / max(up, 1), (R - m - base) / down, (R - 2 * m) / max(c.shape[1] for c in crops))
    out = np.zeros((26, size, size), np.uint8)
    for i, (crop, top) in enumerate(zip(crops, tops)):
        h, w = crop.shape
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        g = np.array(Image.fromarray(crop).resize((nw, nh), Image.LANCZOS))
        canvas = np.zeros((R, R), np.uint8)
        py, px = int(round(base + top * scale)), (R - nw) // 2
        py0, px0 = max(py, 0), max(px, 0)
        py1, px1 = min(py + nh, R), min(px + nw, R)
        canvas[py0:py1, px0:px1] = g[py0 - py:py1 - py, px0 - px:px1 - px]
        out[i] = np.array(Image.fromarray(canvas).resize((size, size), Image.BOX))
    # reject "tofu"/symbol fonts: most glyphs identical, or almost no ink
    flat = out.reshape(26, -1).astype(np.int16)
    n_unique = len({tuple(np.round(r / 64).astype(int)) for r in flat})
    if n_unique < 20 or (out > 127).reshape(26, -1).sum(1).min() < 15:
        return None
    return out


def _download_family(entry):
    d, fname, _ = entry
    local_dir = os.path.join(DIRS["fonts"], d.replace("/", "__"))
    os.makedirs(local_dir, exist_ok=True)
    meta_p, font_p = os.path.join(local_dir, "METADATA.pb"), os.path.join(local_dir, fname)
    try:
        if not os.path.exists(meta_p):
            open(meta_p, "wb").write(http_get(GF_RAW + d + "/METADATA.pb"))
        if not os.path.exists(font_p):
            open(font_p, "wb").write(http_get(GF_RAW + d + "/" + urllib.request.quote(fname)))
        return meta_p, font_p
    except Exception as e:
        print("  download failed:", d, e)
        return None


def deduplicate(glyphs, thr):
    """Indices to keep after removing fonts that are pixel-near-identical to an earlier one."""
    x = torch.from_numpy(glyphs[:, :, ::2, ::2].reshape(len(glyphs), -1).astype(np.float32) / 255)
    sq = (x ** 2).sum(1)
    d = (sq[:, None] + sq[None, :] - 2 * x @ x.T) / x.shape[1]   # pairwise mean squared error
    keep = []
    for i in range(len(x)):
        if all(d[i, j] >= thr for j in keep):
            keep.append(i)
    return keep


def split_by_group(meta, seed):
    """Assign whole name-groups to train/val/test so that related fonts never straddle splits."""
    rng = np.random.default_rng(seed)
    groups = meta.groupby("group").size()
    order = rng.permutation(groups.index.values)
    n = len(meta)
    split_of, n_test, n_val = {}, 0, 0
    for g in order:
        if n_test < 0.1 * n:
            split_of[g] = "test"; n_test += groups[g]
        elif n_val < 0.1 * n:
            split_of[g] = "val"; n_val += groups[g]
        else:
            split_of[g] = "train"
    return meta["group"].map(split_of)


def prepare_dataset(cfg):
    """Full automated pipeline: list → download → filter → render → dedupe → split → save."""
    glyph_p, meta_p = os.path.join(DIRS["data"], "glyphs.npy"), os.path.join(DIRS["data"], "fonts.csv")
    if os.path.exists(glyph_p) and os.path.exists(meta_p):
        print("dataset already prepared:", glyph_p)
        return
    cands = list_candidate_families(cfg)
    rng = np.random.default_rng(cfg.split_seed)
    cands = [cands[i] for i in rng.permutation(len(cands))][: cfg.max_candidates]
    print(f"{len(cands)} candidate families; downloading ...")
    with ThreadPoolExecutor(16) as pool:
        paths = list(pool.map(_download_family, cands))
    rows, glyphs, per_group, reasons = [], [], {}, {"cmap": 0, "render": 0, "group_cap": 0}
    for (d, fname, _), p in zip(cands, paths):
        if p is None or len(rows) >= cfg.n_fonts:
            continue
        info = parse_metadata(open(p[0], encoding="utf-8", errors="ignore").read())
        info["family"] = info["family"] or d.split("/")[1]
        grp = family_group(info["family"])
        if per_group.get(grp, 0) >= cfg.max_per_group:
            reasons["group_cap"] += 1; continue
        if not has_all_uppercase(p[1]):
            reasons["cmap"] += 1; continue
        try:
            g = render_font(p[1], cfg.img_size)
        except Exception as e:                    # e.g. FreeType "execution context too long"
            print(f"  skip {d}: {type(e).__name__}: {e}")
            g = None
        if g is None:
            reasons["render"] += 1; continue
        per_group[grp] = per_group.get(grp, 0) + 1
        rows.append(dict(info, group=grp, file=os.path.relpath(p[1], CFG.work_dir)))
        glyphs.append(g)
    glyphs = np.stack(glyphs)
    print(f"accepted {len(rows)} fonts; rejected: {reasons}")
    keep = deduplicate(glyphs, cfg.dedup_mse)
    print(f"removed {len(rows) - len(keep)} near-duplicate fonts")
    meta = pd.DataFrame([rows[i] for i in keep])
    glyphs = glyphs[keep]
    meta["split"] = split_by_group(meta, cfg.split_seed)
    meta.insert(0, "font_idx", np.arange(len(meta)))
    np.save(glyph_p, glyphs)
    meta.to_csv(meta_p, index=False)
    print(meta["split"].value_counts().to_dict())


prepare_dataset(CFG)
GLYPHS_NP = np.load(os.path.join(DIRS["data"], "glyphs.npy"))      # (N, 26, 64, 64) uint8
META = pd.read_csv(os.path.join(DIRS["data"], "fonts.csv"))
SPLIT_IDS = {s: META.index[META.split == s].to_numpy() for s in ["train", "val", "test"]}
print({s: len(v) for s, v in SPLIT_IDS.items()}, "fonts;", GLYPHS_NP.shape)

# %% [markdown]
# ## 3. Dataset visualisation and quality checks
# * Random fonts from each split (check rendering, baseline, scale).
# * Category distribution per split (are the splits comparable?).
# * Leakage check: for every test font, the distance to its **nearest training font** compared
#   with the same statistic inside the training set. If test fonts were near-copies of
#   training fonts we would see test distances near 0.

# %%
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.constrained_layout.use": True})


def savefig(fig, name):
    fig.savefig(os.path.join(DIRS["figures"], name + ".png"), bbox_inches="tight")
    plt.show()
    plt.close(fig)


def show_dataset_examples(n_per_split=4, seed=0):
    rng = np.random.default_rng(seed)
    picks = [(s, i) for s in ["train", "val", "test"]
             for i in rng.choice(SPLIT_IDS[s], min(n_per_split, len(SPLIT_IDS[s])), replace=False)]
    fig, axes = plt.subplots(len(picks), 1, figsize=(13, 0.62 * len(picks)))
    for ax, (s, i) in zip(np.atleast_1d(axes), picks):
        ax.imshow(np.concatenate(list(GLYPHS_NP[i]), axis=1), cmap="gray_r", vmin=0, vmax=255)
        ax.axhline(0.78 * CFG.img_size, color="tab:red", lw=0.4, alpha=0.5)   # shared baseline row
        ax.set_yticks([]); ax.set_xticks([])
        ax.set_ylabel(f"{s}\n{META.family[i][:18]}", rotation=0, ha="right", va="center", fontsize=7)
    fig.suptitle("Fig. 1  Dataset examples (red line = common baseline)")
    savefig(fig, "fig01_dataset_examples")


def show_split_statistics():
    ct = pd.crosstab(META.category, META.split)
    print("Fonts per category and split:\n", ct, "\n")
    x = torch.from_numpy(GLYPHS_NP[:, :, ::2, ::2].reshape(len(META), -1).astype(np.float32) / 255)
    sq = (x ** 2).sum(1)
    d = ((sq[:, None] + sq[None, :] - 2 * x @ x.T) / x.shape[1]).numpy()
    tr, te = SPLIT_IDS["train"], SPLIT_IDS["test"]
    d_test = d[np.ix_(te, tr)].min(1)
    d_tr = d[np.ix_(tr, tr)] + np.eye(len(tr)) * 1e9
    d_train = d_tr.min(1)
    nn_df = META.loc[te, ["family"]].assign(nearest_train=META.family.values[tr[d[np.ix_(te, tr)].argmin(1)]],
                                            mse=d_test).sort_values("mse")
    print("Closest test↔train pairs (should NOT be the same design):\n", nn_df.head(5).to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    ct.plot.bar(ax=axes[0]); axes[0].set_title("category × split"); axes[0].tick_params(axis="x", rotation=30)
    axes[1].hist(d_train, bins=30, alpha=0.6, density=True, label="train→nearest other train")
    axes[1].hist(d_test, bins=30, alpha=0.6, density=True, label="test→nearest train")
    axes[1].axvline(CFG.dedup_mse, color="k", ls="--", lw=0.8, label="dedup threshold")
    axes[1].set_xlabel("nearest-neighbour MSE"); axes[1].legend(fontsize=7); axes[1].set_title("leakage check")
    axes[2].imshow(np.concatenate(list(GLYPHS_NP.mean(0)), axis=1)[:, : 13 * CFG.img_size], cmap="gray_r")
    axes[2].set_axis_off(); axes[2].set_title("mean glyph A–M over all fonts")
    fig.suptitle("Fig. 1b  Data quality checks")
    savefig(fig, "fig01b_data_quality")


show_dataset_examples()
show_split_statistics()

# %% [markdown]
# ## 4. Dataset and DataLoader
#
# **One training example ("episode")** = a font *f*, a target letter *t*, and *k* reference
# letters of the same font, drawn **without** *t*. During training *k* ~ Uniform{1,…,8}, so a
# single model covers every reference count used in the ablation (k = 1, 2, 4, 8 are all
# in-distribution).
#
# To support variable *k* in a batch, references are padded to 8 slots and a boolean
# `ref_mask` marks the real ones. The `Dataset` returns only *indices*; images are gathered
# from one uint8 tensor that lives on the GPU (`gather_batch`). This keeps data loading
# trivial and fast.
#
# | tensor | shape | meaning |
# |---|---|---|
# | `refs` | (B, 8, 1, 64, 64) | reference glyphs (padding slots are zeros) |
# | `ref_ids` | (B, 8) | which letter each reference is |
# | `ref_mask` | (B, 8) bool | which slots are real |
# | `target` | (B,) | requested letter index 0–25 |
# | `x` | (B, 1, 64, 64) | ground-truth target glyph |
#
# **Evaluation queries are fixed and saved to disk** once (`eval_queries.csv`) and reused by
# *every* model and seed:
# * `random` protocol — per test font, a random order of 8 reference letters; k = 1, 2, 4, 8
#   use the **nested prefixes** of that order (1 ⊂ 2 ⊂ 4 ⊂ 8) and all k share the **same 18
#   target letters** (those not among the 8). So changing k changes only the information given.
# * `struct_*` protocols — 4 references that are all straight (E H L T), all diagonal
#   (A K V X), all curved (C O S G), or mixed (H A O S); common targets = the 14 other letters.
# * `train_random` — the `random` protocol on a subset of *training* fonts → generalisation gap.
# * `val` — validation queries used during training for checkpoint selection.

# %%
STRUCT_SETS = {"straight": "EHLT", "diagonal": "AKVX", "curved": "COSG", "mixed": "HAOS"}
STRUCT_TARGETS = [c for c in LETTERS if c not in set("".join(STRUCT_SETS.values()))]
LETTER_TYPE = {**{c: "straight" for c in "EFHILT"}, **{c: "diagonal" for c in "AKMNVWXYZ"},
               **{c: "curved" for c in "BCDGJOPQRSU"}}

G_ALL = torch.from_numpy(GLYPHS_NP).to(DEVICE)        # uint8 (N, 26, 64, 64) on the device


class TrainEpisodes(Dataset):
    """Every (font, target) pair of the given fonts once per epoch, with fresh random references."""

    def __init__(self, font_ids, cfg, seed):
        self.pairs = [(int(f), t) for f in font_ids for t in range(26)]
        self.cfg, self.rng = cfg, np.random.default_rng(seed)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        f, t = self.pairs[i]
        k = int(self.rng.integers(self.cfg.train_k_min, self.cfg.train_k_max + 1))
        refs = self.rng.choice([c for c in range(26) if c != t], size=k, replace=False)  # target excluded
        ref_ids = np.zeros(self.cfg.max_refs, np.int64); ref_ids[:k] = refs
        mask = np.zeros(self.cfg.max_refs, bool); mask[:k] = True
        return {"font": f, "target": t, "ref_ids": ref_ids, "ref_mask": mask}


class QueryDataset(Dataset):
    """Fixed, pre-generated evaluation queries (rows of a DataFrame)."""

    def __init__(self, q):
        self.font, self.target = q.font.to_numpy(), q.target.to_numpy()
        self.ref_ids = np.stack([np.array(list(map(int, s.split(","))), np.int64) for s in q.ref_ids])
        self.mask = np.arange(CFG.max_refs)[None, :] < q.k.to_numpy()[:, None]

    def __len__(self):
        return len(self.font)

    def __getitem__(self, i):
        return {"font": int(self.font[i]), "target": int(self.target[i]),
                "ref_ids": self.ref_ids[i], "ref_mask": self.mask[i], "row": i}


def gather_batch(batch):
    """Turn index batch into image tensors on DEVICE."""
    f = batch["font"].to(DEVICE)
    ref_ids, mask = batch["ref_ids"].to(DEVICE), batch["ref_mask"].to(DEVICE)
    t = batch["target"].to(DEVICE)
    refs = G_ALL[f[:, None], ref_ids].float().div(255).unsqueeze(2) * mask[:, :, None, None, None]
    x = G_ALL[f, t].float().div(255).unsqueeze(1)
    return refs, ref_ids, mask, t, x


def _query_rows(font_ids, protocol, rng, cfg, n_episodes):
    rows = []
    for f in font_ids:
        for e in range(n_episodes):
            order = rng.permutation(26)
            refs8, targets = order[: cfg.max_refs], sorted(order[cfg.max_refs:])
            for k in cfg.eval_ks:
                ref_str = ",".join(map(str, list(refs8[:k]) + [0] * (cfg.max_refs - k)))
                rows += [dict(protocol=protocol, font=int(f), episode=e, k=k, target=int(t),
                              ref_ids=ref_str) for t in targets]
    return rows


def make_queries(cfg):
    path = os.path.join(DIRS["data"], "eval_queries.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    rng = np.random.default_rng(cfg.split_seed + 1)
    rows = _query_rows(SPLIT_IDS["test"], "random", rng, cfg, cfg.eval_episodes_per_font)
    sub = rng.choice(SPLIT_IDS["train"], min(cfg.n_train_eval_fonts, len(SPLIT_IDS["train"])), replace=False)
    rows += _query_rows(np.sort(sub), "train_random", rng, cfg, cfg.eval_episodes_per_font)
    for name, refs in STRUCT_SETS.items():
        ref_str = ",".join(str(L2I[c]) for c in refs) + ",0" * (cfg.max_refs - 4)
        rows += [dict(protocol="struct_" + name, font=int(f), episode=0, k=4, target=L2I[t], ref_ids=ref_str)
                 for f in SPLIT_IDS["test"] for t in STRUCT_TARGETS]
    # validation queries: one episode per val font, k cycling through 1,2,4,8
    for j, f in enumerate(SPLIT_IDS["val"]):
        order = rng.permutation(26)
        k = cfg.eval_ks[j % len(cfg.eval_ks)]
        ref_str = ",".join(map(str, list(order[:k]) + [0] * (cfg.max_refs - k)))
        rows += [dict(protocol="val", font=int(f), episode=0, k=k, target=int(t), ref_ids=ref_str)
                 for t in order[cfg.max_refs:]]
    q = pd.DataFrame(rows)
    q.to_csv(path, index=False)
    return q


QUERIES = make_queries(CFG)
# sanity checks: the target is never among the (real) references
_qd = QueryDataset(QUERIES)
assert not (((_qd.ref_ids == _qd.target[:, None]) & _qd.mask).any()), "target leaked into references!"
_b = next(iter(DataLoader(TrainEpisodes(SPLIT_IDS["train"], CFG, 0), batch_size=4)))
assert not ((_b["ref_ids"] == _b["target"][:, None]) & _b["ref_mask"]).any()
print(QUERIES.groupby("protocol").size().to_dict())
print("example batch shapes:", [tuple(t.shape) for t in gather_batch(_b)])
