# %% [markdown]
# ## 10. Ablation experiments — how they are obtained
#
# No extra training is needed for the ablations; they come from the evaluation design:
#
# * **Ablation 1 (number of references).** Every model was trained with k ~ U{1..8}, and the
#   saved `random` queries evaluate each test font at k = 1, 2, 4, 8 with **nested reference
#   subsets** and **the same 18 targets**. So the curve "metric vs k" changes *only* the amount
#   of reference information. (Fig. 5)
# * **Ablation 2 (β).** Three CVAE configurations that differ *only* in β ∈ {0.1, 1, 4}
#   (same architecture, data order, epochs, selection rule). (Figs. 6, 8, 9)
# * **Structural content of references.** `struct_*` protocols: 4 straight / diagonal /
#   curved / mixed references, same 14 targets. (§14)
#
# ## 11. Multiple-seed experiments
# 4 configurations × 5 seeds = **20 training runs** (debug preset: 4 × 2 = 8). The seed controls
# weight initialisation, data order, and reference sampling; the data split and evaluation
# queries are fixed. Each run is trained, then evaluated; both steps are skipped if their
# outputs already exist on Drive, so this cell can be re-run after a disconnect.

# %%
RUNS = [("det", None, s) for s in CFG.seeds] + [("cvae", b, s) for b in CFG.betas for s in CFG.seeds]
print(f"{len(RUNS)} runs:", [run_name(*r) for r in RUNS])

t_start = time.time()
for kind, beta, seed in RUNS:
    rdir = train_run(kind, beta, seed)
    evaluate_run(rdir)
print(f"all runs done in {(time.time() - t_start) / 60:.1f} min")

# %% [markdown]
# ## 12. Statistical aggregation
# Every metric is first averaged over all queries of a run (→ one number per run), then
# reported as **mean ± standard deviation over the seeds**. The std therefore measures
# training variability (init + data order), not variability over test fonts.
#
# For the Det-vs-CVAE comparison we use **Welch's t-test across seeds** (n = 5 per group, so
# only large effects can be detected — a non-significant p does *not* show equivalence).

# %%
def label_of(kind, beta):
    return "Det" if kind == "det" else f"CVAE β={float(beta):g}"


LABELS = ["Det"] + [label_of("cvae", b) for b in CFG.betas]
ALL = pd.concat([evaluate_run(os.path.join(DIRS["runs"], run_name(*r)))[0] for r in RUNS], ignore_index=True)
ALL["label"] = [label_of(k, b) for k, b in zip(ALL.kind, ALL.beta)]
LATENT = {run_name(*r): evaluate_run(os.path.join(DIRS["runs"], run_name(*r)))[1] for r in RUNS}
HIST = {run_name(*r): pd.DataFrame(json.load(open(os.path.join(DIRS["runs"], run_name(*r), "history.json"))))
        for r in RUNS}

MAIN = ["mse", "iou", "ssim", "clf_acc", "retrieval", "stroke_err", "width_err", "aspect_err", "sharpness"]
SAMP = ["mse", "iou", "ssim", "clf_acc", "retrieval", "sharpness"]


ID_COLS = {"beta", "seed", "font", "episode", "k", "target"}


def per_run(df, protocol="random", by=()):
    """Average all metrics over the queries of each run (optionally per k etc.) → one row per run."""
    d = df[df.protocol == protocol]
    cols = [c for c in d.select_dtypes("number").columns if c not in ID_COLS]
    return d.groupby(["label", "seed", *by])[cols].mean().reset_index()


def mean_std(rl, cols, by=()):
    g = rl.groupby(["label", *by])[cols]
    return g.mean(), g.std(ddof=1)


def fmt(m, s, digits=4):
    return f"{m:.{digits}f} ± {s:.{digits}f}" if np.isfinite(s) else f"{m:.{digits}f}"


def results_table(protocol="random", k=None):
    d = ALL if k is None else ALL[ALL.k == k]
    rl = per_run(d, protocol)
    rows = []
    for lab in LABELS:
        r = rl[rl.label == lab]
        name = lab if lab == "Det" else lab + " (z=0)"
        rows.append({"model": name, **{c: fmt(r[c].mean(), r[c].std(ddof=1)) for c in MAIN}})
        if lab != "Det":
            rows.append({"model": lab + " (sampled avg)",
                         **{c: (fmt(r["samp_" + c].mean(), r["samp_" + c].std(ddof=1)) if c in SAMP else "—")
                            for c in MAIN}})
    return pd.DataFrame(rows).set_index("model")


def significance_table(k=4):
    rl = per_run(ALL[ALL.k == k], "random")
    det = rl[rl.label == "Det"]
    rows = []
    for lab in LABELS[1:]:
        r = rl[rl.label == lab]
        for c in ["mse", "iou", "ssim", "clf_acc", "retrieval"]:
            for col, mode in [(c, "z=0"), ("samp_" + c, "sampled")]:
                if len(r) > 1 and len(det) > 1:
                    t, p = stats.ttest_ind(r[col], det[c], equal_var=False)
                else:
                    p = np.nan
                rows.append({"model": lab, "mode": mode, "metric": c,
                             "diff_vs_Det": r[col].mean() - det[c].mean(), "welch_p": p})
    return pd.DataFrame(rows)


def generalisation_table():
    rows = []
    for lab in LABELS:
        te = per_run(ALL[ALL.label == lab], "random")
        tr = per_run(ALL[ALL.label == lab], "train_random")
        gap = tr.set_index("seed")["mse"] - te.set_index("seed")["mse"]
        rows.append({"model": lab, "train-font MSE": fmt(tr.mse.mean(), tr.mse.std(ddof=1)),
                     "test-font MSE": fmt(te.mse.mean(), te.mse.std(ddof=1)),
                     "gap (test − train)": fmt(-gap.mean(), gap.std(ddof=1)),
                     "train-font retrieval": fmt(tr.retrieval.mean(), tr.retrieval.std(ddof=1), 3),
                     "test-font retrieval": fmt(te.retrieval.mean(), te.retrieval.std(ddof=1), 3)})
    return pd.DataFrame(rows).set_index("model")


def latent_table():
    rl = per_run(ALL[ALL.kind == "cvae"], "random")
    rows = []
    for b in CFG.betas:
        lab = label_of("cvae", b)
        r = rl[rl.label == lab]
        lat = [LATENT[run_name("cvae", b, s)] for s in CFG.seeds]
        au = np.array([l["active_units"] for l in lat]); klt = np.array([l["kl_total"] for l in lat])
        gap = r.mse - r.post_mse
        rows.append({"model": lab, "KL total (nats)": fmt(klt.mean(), klt.std(ddof=1), 2),
                     f"active units /{CFG.latent_dim}": fmt(au.mean(), au.std(ddof=1), 1),
                     "MSE z=0": fmt(r.mse.mean(), r.mse.std(ddof=1)),
                     "MSE z=μ_post (diag.)": fmt(r.post_mse.mean(), r.post_mse.std(ddof=1)),
                     "latent usage gap": fmt(gap.mean(), gap.std(ddof=1)),
                     "div L1": fmt(r.div_l1.mean(), r.div_l1.std(ddof=1)),
                     "div 1−IoU": fmt(r.div_1miou.mean(), r.div_1miou.std(ddof=1)),
                     "edge frac of var": fmt(r.div_edge_frac.mean(), r.div_edge_frac.std(ddof=1), 3),
                     "sample char acc": fmt(r.samp_clf_acc.mean(), r.samp_clf_acc.std(ddof=1), 3),
                     "oracle best-of-S MSE (NOT accuracy)": fmt(r.oracle_best_mse.mean(), r.oracle_best_mse.std(ddof=1))})
    return pd.DataFrame(rows).set_index("model")


def save_table(df, name):
    df.to_csv(os.path.join(DIRS["results"], name + ".csv"))
    print(f"\n=== {name} ===")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string())


save_table(results_table(k=4), "table1_main_k4")
save_table(results_table(), "table1b_main_all_k")
save_table(significance_table(4), "table2_significance_k4")
save_table(generalisation_table(), "table3_generalisation")
save_table(latent_table(), "table4_latent_diversity")
print("\nclassifier reference accuracy on real test glyphs:",
      json.load(open(os.path.join(DIRS["results"], "classifier.json"))))

# %% [markdown]
# ## 13. Results visualisation
# All figures are saved as PNG (200 dpi) in `figures/`. Error bars/bands = ± 1 std over seeds.

# %%
COLORS = {"Det": "#444444", **{label_of("cvae", b): c for b, c in zip(CFG.betas, ["#1f77b4", "#d62728", "#2ca02c"])}}
SEED0 = CFG.seeds[0]
MODELS0 = {lab: load_model(os.path.join(DIRS["runs"], run_name("det" if lab == "Det" else "cvae",
                                                                  None if lab == "Det" else b, SEED0)))[0]
           for lab, b in zip(LABELS, [None] + list(CFG.betas))}
MAIN_CVAE = label_of("cvae", 1.0) if 1.0 in CFG.betas else LABELS[1]


def fig_loss_curves():
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for lab in LABELS:
        runs = [run_name("det", None, s) if lab == "Det" else run_name("cvae", float(lab.split("=")[1]), s)
                for s in CFG.seeds]
        H = [HIST[r] for r in runs]
        ep = H[0].epoch
        for ax, col, ls in [(axes[0], "train_recon", "-"), (axes[1], "val_gen_bce", "-"), (axes[2], "train_kl", "-")]:
            if col == "train_kl" and lab == "Det":
                continue
            v = np.stack([h[col] for h in H])
            ax.plot(ep, v.mean(0), ls, color=COLORS[lab], label=lab)
            ax.fill_between(ep, v.mean(0) - v.std(0), v.mean(0) + v.std(0), color=COLORS[lab], alpha=0.2)
        if lab != "Det":
            v = np.stack([h["val_loss"] - h["val_kl"] * float(lab.split("=")[1]) for h in H])   # val recon with posterior z
            axes[1].plot(ep, v.mean(0), ":", color=COLORS[lab])
    axes[0].set_title("train reconstruction\n(CVAE: z ~ q(z|x,y))"); axes[0].set_ylabel("BCE (nats / glyph)")
    axes[1].set_title("val: generation z=0 (solid)\nvs posterior recon (dotted)")
    axes[2].set_title("train KL (nats)")
    for a in axes:
        a.set_xlabel("epoch")
    axes[0].legend()
    fig.suptitle("Fig. 2  Training and validation curves (mean ± std over seeds)")
    savefig(fig, "fig02_loss_curves")


def _inputs_from_query(font, ref_letters, target_letter):
    ids = [L2I[c] for c in ref_letters]
    refs = torch.zeros(1, CFG.max_refs, 1, 64, 64, device=DEVICE)
    refs[0, : len(ids), 0] = G_ALL[font, ids].float() / 255
    ref_ids = torch.zeros(1, CFG.max_refs, dtype=torch.long, device=DEVICE); ref_ids[0, : len(ids)] = torch.tensor(ids)
    mask = torch.zeros(1, CFG.max_refs, dtype=torch.bool, device=DEVICE); mask[0, : len(ids)] = True
    return refs, ref_ids, mask, torch.tensor([L2I[target_letter]], device=DEVICE)


@torch.no_grad()
def predict(model, refs, ref_ids, mask, target, n_samples=0):
    p = torch.sigmoid(model.predict_logits(refs, ref_ids, mask, target))
    if n_samples and model.kind == "cvae":
        return p, torch.sigmoid(model.sample_logits(refs, ref_ids, mask, target, n_samples))
    return p, None


def _img(ax, a, title=None, box=None):
    ax.imshow(a, cmap="gray_r", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(box is not None); s.set_color(box or "k"); s.set_linewidth(1.5)
    if title:
        ax.set_title(title, fontsize=7)


def fig_side_by_side(n_fonts=4, k=4, n_targets=5):
    q = QUERIES[(QUERIES.protocol == "random") & (QUERIES.k == k) & (QUERIES.episode == 0)]
    fonts = q.font.unique()[:n_fonts]
    cols = ["refs", "GT", "Det", MAIN_CVAE + "\nz=0", "sample 1", "sample 2", "sample 3"]
    fig, axes = plt.subplots(n_fonts * n_targets, len(cols) + k - 1, figsize=(1.0 * (len(cols) + k - 1), 1.05 * n_fonts * n_targets))
    for fi, f in enumerate(fonts):
        qq = q[q.font == f]
        refs_l = [LETTERS[int(i)] for i in qq.ref_ids.iloc[0].split(",")[:k]]
        for ti, t in enumerate(qq.target.iloc[:: max(1, len(qq) // n_targets)][:n_targets]):
            r = fi * n_targets + ti
            inp = _inputs_from_query(f, refs_l, LETTERS[t])
            for j in range(k):
                _img(axes[r, j], inp[0][0, j, 0].cpu(), "ref" if r == 0 else None, box="tab:blue")
            pd_, _ = predict(MODELS0["Det"], *inp)
            pc, sm = predict(MODELS0[MAIN_CVAE], *inp, n_samples=3)
            ims = [G_ALL[f, t].float().cpu() / 255, pd_[0, 0].cpu(), pc[0, 0].cpu()] + [sm[i, 0, 0].cpu() for i in range(3)]
            for j, im in enumerate(ims):
                _img(axes[r, k + j], im, cols[j + 1] if r == 0 else None)
            axes[r, 0].set_ylabel(f"{META.family[f][:12]}\n→{LETTERS[t]}", fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(f"Fig. 3  References (blue), ground truth, Det, CVAE (z=0) and CVAE samples — unseen fonts, k={k}, seed {SEED0}")
    savefig(fig, "fig03_side_by_side")


def fig_alphabet(ref_letters="ABRS", n_fonts=3):
    fonts = SPLIT_IDS["test"][:n_fonts]
    rows = ["GT", "Det", MAIN_CVAE + " z=0", MAIN_CVAE + " sample"]
    fig, axes = plt.subplots(n_fonts * len(rows), 26, figsize=(13, 0.55 * n_fonts * len(rows)))
    for fi, f in enumerate(fonts):
        for li, c in enumerate(LETTERS):
            inp = _inputs_from_query(f, ref_letters, c)
            pd_, _ = predict(MODELS0["Det"], *inp)
            pc, sm = predict(MODELS0[MAIN_CVAE], *inp, n_samples=1)
            is_ref = c in ref_letters
            gt = G_ALL[f, L2I[c]].float().cpu() / 255
            for ri, im in enumerate([gt, pd_[0, 0].cpu(), pc[0, 0].cpu(), sm[0, 0, 0].cpu()]):
                ax = axes[fi * len(rows) + ri, li]
                _img(ax, gt if is_ref else im, box="tab:blue" if is_ref else None)
                if li == 0:
                    ax.set_ylabel(f"{META.family[f][:12]}\n{rows[ri]}" if ri == 0 else rows[ri], fontsize=6,
                                  rotation=0, ha="right", va="center")
    fig.suptitle(f"Fig. 4  Full alphabet completion from references {', '.join(ref_letters)} (blue boxes = given references)")
    savefig(fig, "fig04_alphabet_completion")


def _errplot(ax, x, rl, lab, col, **kw):
    g = rl[rl.label == lab].groupby("k" if "k" in rl else "beta")[col]
    ax.errorbar(x, g.mean().values, yerr=g.std(ddof=1).values, capsize=3, marker="o", ms=4, **kw)


def fig_vs_k():
    rl = per_run(ALL, "random", by=("k",))
    mets = [("mse", "MSE ↓"), ("iou", "IoU ↑"), ("clf_acc", "char. accuracy ↑"), ("retrieval", "font retrieval ↑")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, (m, t) in zip(axes, mets):
        for lab in LABELS:
            _errplot(ax, CFG.eval_ks, rl, lab, m, color=COLORS[lab], label=lab + ("" if lab == "Det" else " z=0"))
            if lab != "Det" and lab == MAIN_CVAE:
                _errplot(ax, CFG.eval_ks, rl, lab, "samp_" + m, color=COLORS[lab], ls="--", label=lab + " sampled")
        ax.set_xscale("log", base=2); ax.set_xticks(CFG.eval_ks); ax.set_xticklabels(CFG.eval_ks)
        ax.set_xlabel("number of reference letters k"); ax.set_title(t)
    axes[0].legend(fontsize=7)
    fig.suptitle("Fig. 5  Ablation 1: performance vs number of references (unseen fonts, same 18 targets for all k)")
    savefig(fig, "fig05_vs_k")


def fig_vs_beta():
    rl = per_run(ALL, "random")
    rl["beta"] = rl.label.map(lambda l: float(l.split("=")[1]) if "=" in l else np.nan)
    mets = [("mse", "MSE ↓"), ("iou", "IoU ↑"), ("clf_acc", "char. accuracy ↑"), ("retrieval", "font retrieval ↑"), ("sharpness", "sharpness ratio (1 = GT)")]
    fig, axes = plt.subplots(1, len(mets), figsize=(17, 3.2))
    cv = rl[rl.label != "Det"].sort_values("beta")
    for ax, (m, t) in zip(axes, mets):
        for col, ls, lab in [(m, "-", "CVAE z=0"), ("samp_" + m, "--", "CVAE sampled")]:
            g = cv.groupby("beta")[col]
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.std(ddof=1).values, ls=ls, marker="o", ms=4,
                        capsize=3, color="#d62728", label=lab)
        d = rl[rl.label == "Det"][m]
        ax.axhspan(d.mean() - d.std(ddof=1), d.mean() + d.std(ddof=1), color="#444444", alpha=0.15)
        ax.axhline(d.mean(), color="#444444", label="Det (± std)")
        ax.set_xscale("log"); ax.set_xticks(CFG.betas); ax.set_xticklabels([f"{b:g}" for b in CFG.betas])
        ax.set_xlabel("β"); ax.set_title(t)
    axes[0].legend(fontsize=7)
    fig.suptitle("Fig. 6  Ablation 2: performance vs β (all k pooled)")
    savefig(fig, "fig06_vs_beta")


def fig_model_comparison():
    rl = per_run(ALL, "random")
    mets = [("mse", "MSE ↓"), ("iou", "IoU ↑"), ("ssim", "SSIM ↑"), ("clf_acc", "char. acc ↑"),
            ("retrieval", "font retrieval ↑"), ("stroke_err", "stroke-width err (px) ↓"), ("aspect_err", "aspect err ↓")]
    fig, axes = plt.subplots(1, len(mets), figsize=(18, 3.4))
    for ax, (m, t) in zip(axes, mets):
        xs, names = 0, []
        for lab in LABELS:
            r = rl[rl.label == lab]
            ax.bar(xs, r[m].mean(), yerr=r[m].std(ddof=1), color=COLORS[lab], capsize=3)
            ax.scatter(np.full(len(r), xs), r[m], s=6, color="k", zorder=3)
            names.append(lab.replace("CVAE ", "")); xs += 1
            if lab != "Det" and m in SAMP:
                ax.bar(xs, r["samp_" + m].mean(), yerr=r["samp_" + m].std(ddof=1), color=COLORS[lab], alpha=0.45, hatch="//", capsize=3)
                names.append("samp"); xs += 1
        ax.set_xticks(range(xs)); ax.set_xticklabels(names, rotation=60, fontsize=7); ax.set_title(t)
    fig.suptitle("Fig. 7  All models on unseen fonts (bars = mean ± std over seeds, dots = seeds, hatched = sampled avg)")
    savefig(fig, "fig07_model_comparison")


def fig_diversity():
    rl = per_run(ALL[ALL.kind == "cvae"], "random", by=("k",))
    mets = [("div_l1", "pairwise L1 between samples"), ("div_1miou", "pairwise 1 − IoU"),
            ("div_edge_frac", "share of variance at contours"), ("samp_clf_acc", "char. acc of samples"),
            ("samp_retrieval", "font retrieval of samples")]
    fig, axes = plt.subplots(1, len(mets), figsize=(17, 3.2))
    for ax, (m, t) in zip(axes, mets):
        for lab in LABELS[1:]:
            _errplot(ax, CFG.eval_ks, rl, lab, m, color=COLORS[lab], label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(CFG.eval_ks); ax.set_xticklabels(CFG.eval_ks)
        ax.set_xlabel("k"); ax.set_title(t)
    axes[0].legend(fontsize=7)
    fig.suptitle("Fig. 8  Output diversity vs β (and k): is diversity meaningful or edge jitter?")
    savefig(fig, "fig08_diversity")


def fig_kl_dims():
    fig, axes = plt.subplots(1, len(CFG.betas), figsize=(4.5 * len(CFG.betas), 3), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), CFG.betas):
        kl = np.stack([sorted(LATENT[run_name("cvae", b, s)]["kl_per_dim"], reverse=True) for s in CFG.seeds])
        ax.bar(range(kl.shape[1]), kl.mean(0), yerr=kl.std(0), color=COLORS[label_of("cvae", b)], capsize=1)
        au = np.mean([LATENT[run_name("cvae", b, s)]["active_units"] for s in CFG.seeds])
        ax.set_title(f"β={b:g}: total KL {kl.sum(1).mean():.1f} nats, active units {au:.1f}/{CFG.latent_dim}")
        ax.set_xlabel("latent dimension (sorted by KL)")
    np.atleast_1d(axes)[0].set_ylabel("mean KL per dim (nats)")
    fig.suptitle("Fig. 9  KL divergence per latent dimension (posterior collapse diagnostic)")
    savefig(fig, "fig09_kl_per_dim")


def fig_failure_cases(n=8, k=4):
    lab = MAIN_CVAE
    d = ALL[(ALL.protocol == "random") & (ALL.k == k) & (ALL.label == lab) & (ALL.seed == SEED0)]
    worst = d.nlargest(n, "mse")
    qref = QUERIES[(QUERIES.protocol == "random") & (QUERIES.k == k)]
    fig, axes = plt.subplots(n, k + 3, figsize=(1.1 * (k + 3), 1.1 * n))
    for r, (_, w) in enumerate(worst.iterrows()):
        refs_ids = qref[(qref.font == w.font) & (qref.episode == w.episode)].ref_ids.iloc[0]
        refs_l = [LETTERS[int(i)] for i in refs_ids.split(",")[:k]]
        inp = _inputs_from_query(int(w.font), refs_l, LETTERS[int(w.target)])
        for j in range(k):
            _img(axes[r, j], inp[0][0, j, 0].cpu(), "ref" if r == 0 else None, box="tab:blue")
        pd_, _ = predict(MODELS0["Det"], *inp)
        pc, _ = predict(MODELS0[lab], *inp)
        for j, (im, t) in enumerate([(G_ALL[int(w.font), int(w.target)].float().cpu() / 255, "GT"),
                                     (pd_[0, 0].cpu(), "Det"), (pc[0, 0].cpu(), lab + " z=0")]):
            _img(axes[r, k + j], im, t if r == 0 else None)
        axes[r, 0].set_ylabel(f"{META.family[int(w.font)][:12]}\n{META.category[int(w.font)][:10]}\nMSE {w.mse:.3f}",
                              fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(f"Fig. 10  Worst {n} test queries for {lab} (seed {SEED0}, k={k}) — not cherry-picked: ranked by MSE")
    savefig(fig, "fig10_failure_cases")


for f in [fig_loss_curves, fig_side_by_side, fig_alphabet, fig_vs_k, fig_vs_beta, fig_model_comparison,
          fig_diversity, fig_kl_dims, fig_failure_cases]:
    f()

# %% [markdown]
# ## 14. Failure analysis
#
# Each potential failure is paired with (i) a measurement in this notebook and (ii) the
# mathematical / architectural reason it can happen. **Read the numbers below before writing
# conclusions** — the explanations are hypotheses to be confirmed or rejected by the data.
#
# | failure | how we measure it | likely mechanism |
# |---|---|---|
# | Blurry glyphs | sharpness ratio < 1, Fig. 3 | BCE/MSE are minimised by the *conditional mean*; when several glyphs are plausible, the mean is a blur. z = 0 is a single point, so the CVAE mean prediction blurs too. |
# | Wrong letter structure | char. accuracy; per-letter table | one-hot target + small decoder must store 26 skeletons; rare shapes (Q tail, J descender, W) and few references → errors |
# | Missing serifs / details | per-category table (SERIF, DISPLAY) | thin, high-frequency details carry little pixel mass → small loss contribution; 4×4 bottleneck at 64 px |
# | Inconsistent style across letters | font-retrieval accuracy; Fig. 4 | each letter is generated independently given s; nothing ties letters to each other except s |
# | Unusual/decorative fonts | per-category table, worst cases (Fig. 10) | out of the training distribution; mean pooling of a few references cannot capture idiosyncratic ornaments |
# | Too little reference information | metric vs k (Fig. 5); struct reference sets | with k = 1, s describes one letter — weight is visible, but width/curves of other letters are not |
# | Posterior collapse | KL per dim, active units (Fig. 9) | if (s, c) already explain x well, any information in z costs β·KL with little recon benefit → optimum is q = p |
# | Decoder ignores z | latent usage gap ≈ 0; div ≈ 0 | same as above; a powerful decoder + informative condition |
# | Det beats CVAE | Table 1/2 | at test time the CVAE must decode z it was not trained on (posterior ≠ prior); the deterministic model optimises test-time prediction directly |
# | Samples are the *wrong letter* | sample char. acc ≪ z=0 char. acc; Fig. 3/4 sample columns | the posterior sees x, so z can also encode *content* (which letter), not only style residual; prior samples then carry random "letter" information that competes with c. Larger β limits this |
| Diversity = artifacts | edge fraction ≈ 1, sample char. acc ↓ | sampling z from regions of the prior the posterior never covered ("prior holes") produces noisy/jittery strokes |

# %%
def table_by(col, k=4, labels=("Det", MAIN_CVAE)):
    d = ALL[(ALL.protocol == "random") & (ALL.k == k) & ALL.label.isin(labels)].copy()
    if col == "category":
        d["category"] = META.category.values[d.font.values]
    if col == "letter_type":
        d["letter_type"] = [LETTER_TYPE[LETTERS[t]] for t in d.target]
    if col == "letter":
        d["letter"] = [LETTERS[t] for t in d.target]
    g = d.groupby(["label", "seed", col])[["mse", "iou", "clf_acc", "retrieval", "sharpness"]].mean()
    return g.groupby(["label", col]).mean().unstack(0).round(4)


def struct_table():
    d = ALL[ALL.protocol.str.startswith("struct_")].copy()
    d["refs"] = d.protocol.str.replace("struct_", "") + " (" + d.protocol.str.replace("struct_", "").map(STRUCT_SETS) + ")"
    g = d.groupby(["label", "seed", "refs"])[["mse", "iou", "clf_acc", "retrieval"]].mean()
    m, s = g.groupby(["label", "refs"]).mean(), g.groupby(["label", "refs"]).std(ddof=1)
    return pd.DataFrame({c: [fmt(a, b) for a, b in zip(m[c], s[c])] for c in m.columns}, index=m.index)


def head_to_head(k=4):
    """Per test font: is the CVAE (z=0) better than Det on MSE? (averaged over seeds)"""
    d = ALL[(ALL.protocol == "random") & (ALL.k == k)]
    per_font = d.groupby(["label", "font"]).mse.mean().unstack(0)
    return pd.DataFrame({lab: {"fonts where CVAE z=0 has lower MSE than Det": f"{(per_font[lab] < per_font['Det']).sum()}/{len(per_font)}"}
                         for lab in LABELS[1:]}).T


save_table(table_by("category"), "table5_by_category_k4")
save_table(table_by("letter_type"), "table6_by_target_letter_type_k4")
save_table(struct_table(), "table7_reference_structure")
save_table(head_to_head(), "table8_head_to_head")


def fig_per_letter(k=4):
    t = table_by("letter", k)["mse"]
    fig, ax = plt.subplots(figsize=(12, 2.8))
    w = 0.4
    for i, lab in enumerate(t.columns):
        ax.bar(np.arange(26) + (i - 0.5) * w, t[lab].reindex(LETTERS).values, w, color=COLORS[lab], label=lab)
    ax.set_xticks(range(26)); ax.set_xticklabels(LETTERS); ax.set_ylabel("MSE"); ax.legend()
    ax.set_title(f"Fig. 11  MSE per target letter (k={k}, mean over seeds)")
    savefig(fig, "fig11_per_letter")


fig_per_letter()


def print_findings():
    """Data-driven summary statements. Every number is computed; nothing is assumed."""
    rl = per_run(ALL[ALL.k == 4], "random")
    m = rl.groupby("label").mean(numeric_only=True)
    det = m.loc["Det"]
    print("FINDINGS (k = 4, unseen fonts, mean over seeds)")
    for lab in LABELS[1:]:
        r = m.loc[lab]
        better = "lower" if r.mse < det.mse else "higher"
        print(f"- {lab}: z=0 MSE {r.mse:.4f} is {better} than Det {det.mse:.4f}; sampled-avg MSE {r.samp_mse:.4f}; "
              f"char acc z=0 {r.clf_acc:.3f} vs Det {det.clf_acc:.3f}; retrieval {r.retrieval:.3f} vs {det.retrieval:.3f}; "
              f"sharpness {r.sharpness:.2f} vs {det.sharpness:.2f}")
    for b in CFG.betas:
        au = np.mean([LATENT[run_name("cvae", b, s)]["active_units"] for s in CFG.seeds])
        kl = np.mean([LATENT[run_name("cvae", b, s)]["kl_total"] for s in CFG.seeds])
        flag = "  <-- posterior collapse (almost no active units)" if au < 1 else ""
        print(f"- β={b:g}: KL {kl:.2f} nats, active units {au:.1f}/{CFG.latent_dim}{flag}")
    vk = per_run(ALL, "random", by=("k",)).groupby(["label", "k"]).mse.mean().unstack(1)
    for lab in LABELS:
        gains = np.diff(vk.loc[lab].values)
        print(f"- {lab}: MSE by k {dict(zip(CFG.eval_ks, vk.loc[lab].round(4).values))}; successive change {np.round(gains, 4)}")


print_findings()

# %% [markdown]
# ## 15. Final demonstration
# * `demo_font(font_idx, refs, target)` — pick a test font and 4 reference letters, generate a
#   target with the deterministic model and the CVAE (z = 0 and several samples).
# * `demo_alphabet(ref_glyphs)` — complete the whole alphabet.
# * **Bring your own font:** upload a `.ttf/.otf` (rendered with exactly the training pipeline),
#   or upload PNG images of individual letters named `A.png`, `B.png`, … (light or dark
#   background; they are cropped, scaled jointly and placed on the common baseline — assumes
#   the letters have no descenders).
# * Optional: `demo_interpolate` mixes the style vectors of two fonts (s = (1−α)s₁ + αs₂).

# %%
def glyphs_from_font(font_idx, letters):
    return {c: G_ALL[font_idx, L2I[c]].float().cpu().numpy() / 255 for c in letters}


def glyphs_from_ttf(path, letters):
    g = render_font(path, CFG.img_size)
    if g is None:
        raise ValueError("font could not be rendered (missing A–Z?)")
    return {c: g[L2I[c]] / 255.0 for c in letters}


def glyphs_from_images(paths):
    """paths: {letter: image_path}. Normalise like the dataset (joint scale, common baseline)."""
    crops = {}
    for c, p in paths.items():
        a = np.array(Image.open(p).convert("L")).astype(np.float32) / 255
        if a.mean() > 0.5:
            a = 1 - a                                                  # make ink bright
        ys, xs = np.nonzero(a > 0.3)
        crops[c] = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H = (G_ALL[:, L2I["H"]] > 127).any(2).float().sum(1).median().item()   # typical cap height (px)
    base = int(0.78 * CFG.img_size)
    scale = min(H / max(cr.shape[0] for cr in crops.values()), 0.88 * CFG.img_size / max(cr.shape[1] for cr in crops.values()))
    out = {}
    for c, cr in crops.items():
        nh, nw = max(1, round(cr.shape[0] * scale)), max(1, round(cr.shape[1] * scale))
        g = np.array(Image.fromarray((cr * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)) / 255
        canvas = np.zeros((CFG.img_size, CFG.img_size))
        y0, x0 = max(base - nh, 0), (CFG.img_size - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = g[: CFG.img_size - y0]
        out[c] = canvas
    return out


def _inputs(ref_glyphs, target_letter):
    letters = list(ref_glyphs)[: CFG.max_refs]
    refs = torch.zeros(1, CFG.max_refs, 1, 64, 64, device=DEVICE)
    for i, c in enumerate(letters):
        refs[0, i, 0] = torch.as_tensor(ref_glyphs[c], dtype=torch.float32, device=DEVICE)
    ids = torch.zeros(1, CFG.max_refs, dtype=torch.long, device=DEVICE)
    ids[0, : len(letters)] = torch.tensor([L2I[c] for c in letters])
    mask = torch.arange(CFG.max_refs, device=DEVICE)[None] < len(letters)
    return refs, ids, mask, torch.tensor([L2I[target_letter]], device=DEVICE)


def demo_generate(ref_glyphs, target, n_samples=6, truth=None, det=None, cvae=None):
    det, cvae = det or MODELS0["Det"], cvae or MODELS0[MAIN_CVAE]
    inp = _inputs(ref_glyphs, target)
    pd_, _ = predict(det, *inp)
    pc, sm = predict(cvae, *inp, n_samples=n_samples)
    ims = [(g, f"ref {c}") for c, g in ref_glyphs.items()]
    if truth is not None:
        ims.append((truth, f"true {target}"))
    ims += [(pd_[0, 0].cpu(), "Det"), (pc[0, 0].cpu(), "CVAE z=0")] + [(sm[i, 0, 0].cpu(), f"sample {i + 1}") for i in range(n_samples)]
    fig, axes = plt.subplots(1, len(ims), figsize=(1.2 * len(ims), 1.5))
    for ax, (im, t) in zip(axes, ims):
        _img(ax, im, t, box="tab:blue" if t.startswith("ref") else None)
    plt.show(); plt.close(fig)


def demo_font(font_idx, refs="ABRS", target="G", n_samples=6):
    print(f"font: {META.family[font_idx]} ({META.split[font_idx]}, {META.category[font_idx]})")
    demo_generate(glyphs_from_font(font_idx, refs), target, n_samples, truth=G_ALL[font_idx, L2I[target]].float().cpu() / 255)


def demo_alphabet(ref_glyphs, title=""):
    det, cvae = MODELS0["Det"], MODELS0[MAIN_CVAE]
    fig, axes = plt.subplots(3, 26, figsize=(13, 1.8))
    for i, c in enumerate(LETTERS):
        inp = _inputs(ref_glyphs, c)
        pd_, _ = predict(det, *inp)
        pc, sm = predict(cvae, *inp, n_samples=1)
        for r, im in enumerate([pd_[0, 0].cpu(), pc[0, 0].cpu(), sm[0, 0, 0].cpu()]):
            given = c in ref_glyphs
            _img(axes[r, i], ref_glyphs[c] if given else im, box="tab:blue" if given else None)
            if i == 0:
                axes[r, i].set_ylabel(["Det", "CVAE z=0", "CVAE sample"][r], rotation=0, ha="right", fontsize=7)
    fig.suptitle(title or f"alphabet completion from {', '.join(ref_glyphs)} (blue = given)")
    plt.show(); plt.close(fig)


@torch.no_grad()
def demo_interpolate(font_a, font_b, refs="ABRS", target="G", steps=7):
    """Optional: linear interpolation between two fonts' style vectors s."""
    cvae = MODELS0[MAIN_CVAE]
    sa = cvae.ref_enc(*_inputs(glyphs_from_font(font_a, refs), target)[:3])
    sb = cvae.ref_enc(*_inputs(glyphs_from_font(font_b, refs), target)[:3])
    c = F.one_hot(torch.tensor([L2I[target]], device=DEVICE), 26).float()
    fig, axes = plt.subplots(1, steps, figsize=(1.2 * steps, 1.4))
    for ax, a in zip(axes, np.linspace(0, 1, steps)):
        z = torch.zeros(1, cvae.latent_dim, device=DEVICE)
        _img(ax, torch.sigmoid(cvae.decode(z, (1 - a) * sa + a * sb, c))[0, 0].cpu(), f"α={a:.2f}")
    fig.suptitle(f"style interpolation {META.family[font_a]} → {META.family[font_b]}")
    plt.show(); plt.close(fig)


test_font = int(SPLIT_IDS["test"][0])
demo_font(test_font, refs="ABRS", target="G")
demo_alphabet(glyphs_from_font(test_font, "ABRS"), f"{META.family[test_font]}: completion from A, B, R, S")
if len(SPLIT_IDS["test"]) > 1:
    demo_interpolate(int(SPLIT_IDS["test"][0]), int(SPLIT_IDS["test"][1]))

# %% [markdown]
# ### Try your own typeface
# Set `UPLOAD = True` and run the cell. Upload either one `.ttf`/`.otf` file, or 1–8 PNGs
# named after their letters (`A.png`, `R.png`, …).

# %%
UPLOAD = False
if UPLOAD and IN_COLAB:
    from google.colab import files
    up = files.upload()
    fonts_up = [n for n in up if n.lower().endswith((".ttf", ".otf"))]
    if fonts_up:
        refs = glyphs_from_ttf(fonts_up[0], "ABRS")
    else:
        refs = glyphs_from_images({os.path.splitext(n)[0].upper(): n for n in up})
    demo_generate(refs, target="G")
    demo_alphabet(refs)
