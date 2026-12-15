# %% [markdown]
# ## 9. Evaluation pipeline
#
# ### 9a. Independent character classifier
# A small CNN (26 classes) trained **only on training-split fonts** and model-selected on the
# validation fonts, so it has never seen any test family. Generated glyphs are blurrier than
# rendered ones, so the classifier is trained with mild augmentation (small affine jitter and
# random Gaussian blur) to make "recognisable letter" less sensitive to sharpness. Its accuracy
# on *real* test glyphs (clean and blurred) is reported as the reference ceiling.

# %%
def gaussian_kernel(sigma, size=7):
    ax = torch.arange(size, dtype=torch.float32, device=DEVICE) - size // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def blur(x, sigma):
    return F.conv2d(x, gaussian_kernel(sigma), padding=3) if sigma > 0 else x


def augment(x):
    B = len(x)
    ang = (torch.rand(B, device=DEVICE) - 0.5) * 2 * math.radians(5)
    sc = 1 + (torch.rand(B, device=DEVICE) - 0.5) * 0.2
    tr = (torch.rand(B, 2, device=DEVICE) - 0.5) * 0.12
    theta = torch.stack([torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tr[:, 0]], 1),
                         torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, tr[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    sig = random.choice([0, 0, 0.7, 1.0, 1.5])
    return blur(x, sig)


class CharClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 128), nn.Flatten(),
                                 nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 26))

    def forward(self, x):
        return self.net(x)


def _clf_acc(clf, font_ids, sigma=0.0):
    x = G_ALL[torch.as_tensor(font_ids, device=DEVICE)].float().div(255).reshape(-1, 1, 64, 64)
    y = torch.arange(26, device=DEVICE).repeat(len(font_ids))
    with torch.no_grad():
        pred = torch.cat([clf(blur(x[i:i + 512], sigma)).argmax(1) for i in range(0, len(x), 512)])
    return (pred == y).float().mean().item()


def train_classifier(cfg=CFG):
    path = os.path.join(DIRS["runs"], "classifier.pt")
    clf = CharClassifier().to(DEVICE)
    if os.path.exists(path):
        clf.load_state_dict(torch.load(path, map_location=DEVICE))
        clf.eval()
        return clf
    set_seed(0)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    tr = torch.as_tensor(SPLIT_IDS["train"], device=DEVICE)
    X = G_ALL[tr].reshape(-1, 1, 64, 64)
    Y = torch.arange(26, device=DEVICE).repeat(len(tr))
    best = -1
    for ep in range(cfg.clf_epochs):
        clf.train()
        perm = torch.randperm(len(X), device=DEVICE)
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(clf(augment(X[idx].float().div(255))), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        clf.eval()
        acc = _clf_acc(clf, SPLIT_IDS["val"])
        if acc > best:
            best = acc
            torch.save(clf.state_dict(), path)
        print(f"classifier epoch {ep + 1}: val acc {acc:.3f}")
    clf.load_state_dict(torch.load(path, map_location=DEVICE))
    clf.eval()
    res = {"val_acc": _clf_acc(clf, SPLIT_IDS["val"]), "test_acc_clean": _clf_acc(clf, SPLIT_IDS["test"]),
           "test_acc_blur1": _clf_acc(clf, SPLIT_IDS["test"], 1.0)}
    json.dump(res, open(os.path.join(DIRS["results"], "classifier.json"), "w"), indent=1)
    print("classifier:", res)
    return clf


CLASSIFIER = train_classifier()

# %% [markdown]
# ### 9b. Metrics
# All metrics compare a predicted glyph p ∈ [0,1]^{64×64} with the ground truth x.
#
# | metric | measures | why relevant | limitation |
# |---|---|---|---|
# | **MSE** ↓ | mean squared pixel error | direct accuracy | rewards blurry "average" glyphs; a sharp glyph shifted 1 px is punished twice |
# | **IoU** ↑ | overlap of ink masks (threshold 0.5) | silhouette agreement, ignores grey levels | threshold-dependent; thin strokes are fragile |
# | **SSIM** ↑ | local mean/contrast/structure similarity (11×11 Gaussian window) | closer to perceived structure | still pixel-aligned; not designed for binary images |
# | **Char. acc.** ↑ | independent classifier recognises the intended letter | is the *content* right? | says nothing about style; classifier has its own biases |
# | **Font retrieval** ↑ | is the true font the nearest (MSE) among all test fonts' versions of that letter? | **style specificity**: a generic "average" letter fails this even if MSE is OK | depends on the number/variety of test fonts (chance = 1/N) |
# | **Stroke-width error** ↓ | \|w(p) − w(x)\|, w = 2·area/perimeter of the ink mask (px) | weight/boldness | crude for very irregular shapes |
# | **Width / height / aspect error** ↓ | ink bounding-box differences | proportions (condensed vs wide) | ignores interior structure |
# | **Sharpness ratio** (≈1 best) | mean ‖∇p‖ / mean ‖∇x‖ | < 1 ⇒ blurry output | can be inflated by noise |
#
# CVAE outputs are evaluated in two clearly separated ways: **z = 0** (one deterministic
# "best guess", directly comparable to the baseline) and **sampled** (metrics averaged over
# S samples z ~ N(0, I), i.e. the expected quality of a random sample). **Best-of-S** is
# reported only as an *oracle* in the diversity analysis, never as accuracy.
#
# **Diversity** (S samples, same conditioning): mean pairwise L1 distance between samples and
# mean pairwise (1 − IoU); plus the **edge fraction** = share of the per-pixel sample variance
# that lies within ±2 px of the mean glyph's contour. An edge fraction near 1 means the
# "diversity" is boundary jitter/blur rather than structurally different alternatives.
#
# **Latent diagnostics** (use the ground truth, so they are *diagnostics*, not accuracy):
# KL per latent dimension, **active units** (dimensions whose posterior mean varies across
# inputs, Cov(E_q[z_j]) > 0.01, Burda et al. 2016), and the **latent usage gap**
# MSE(decode(z=0)) − MSE(decode(z=μ_posterior)): ≈ 0 ⇒ the decoder ignores z.

# %%
def _ssim_window(size=11, sigma=1.5):
    ax = torch.arange(size, dtype=torch.float32, device=DEVICE) - size // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


SSIM_WIN = _ssim_window()


def ssim(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    w = SSIM_WIN
    mu_a, mu_b = F.conv2d(a, w, padding=5), F.conv2d(b, w, padding=5)
    s_aa = F.conv2d(a * a, w, padding=5) - mu_a ** 2
    s_bb = F.conv2d(b * b, w, padding=5) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_aa + s_bb + C2))
    return m.mean((1, 2, 3))


def erode(m):
    return -F.max_pool2d(-m, 3, 1, 1)


def dilate(m, r=1):
    return F.max_pool2d(m, 2 * r + 1, 1, r)


def iou(pm, xm):
    inter, union = (pm * xm).sum((1, 2, 3)), ((pm + xm) > 0).float().sum((1, 2, 3))
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))


def shape_stats(m):
    """Stroke width (2A/P), ink bbox width, height (px) for binary masks (B,1,H,W)."""
    area = m.sum((1, 2, 3))
    perim = (m - erode(m)).clamp(min=0).sum((1, 2, 3))
    stroke = 2 * area / perim.clamp(min=1)
    cols, rows = m.amax(2).squeeze(1), m.amax(3).squeeze(1)              # (B,W), (B,H)

    def extent(v):
        n = v.shape[1]
        first = v.argmax(1)
        last = n - 1 - v.flip(1).argmax(1)
        return (last - first + 1).float() * (v.amax(1) > 0)
    return stroke, extent(cols), extent(rows)


def grad_mag(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean((1, 2, 3)) + (x[..., :, 1:] - x[..., :, :-1]).abs().mean((1, 2, 3))


def font_retrieval(p, target, font_pos, pool):
    """pool: (Nf, 26, 64, 64) GT of the protocol's fonts; font_pos: index of the true font in pool."""
    cand = pool[:, target].permute(1, 0, 2, 3)                           # (B, Nf, 64, 64)
    d = ((p - cand) ** 2).mean((-1, -2))                                 # (B, Nf)
    return (d.argmin(1) == font_pos).float()


def glyph_metrics(p, x, target, font_pos, pool):
    """Dict of per-example metrics (each a (B,) tensor)."""
    pm, xm = (p > 0.5).float(), (x > 0.5).float()
    sw_p, w_p, h_p = shape_stats(pm)
    sw_x, w_x, h_x = shape_stats(xm)
    with torch.no_grad():
        clf_ok = (CLASSIFIER(p).argmax(1) == target).float()
    return {
        "mse": ((p - x) ** 2).mean((1, 2, 3)),
        "iou": iou(pm, xm),
        "ssim": ssim(p, x),
        "clf_acc": clf_ok,
        "retrieval": font_retrieval(p, target, font_pos, pool),
        "stroke_err": (sw_p - sw_x).abs(),
        "width_err": (w_p - w_x).abs(),
        "height_err": (h_p - h_x).abs(),
        "aspect_err": (w_p / h_p.clamp(min=1) - w_x / h_x.clamp(min=1)).abs(),
        "sharpness": grad_mag(p) / grad_mag(x).clamp(min=1e-6),
    }


# %% [markdown]
# ### 9c. Evaluating one trained run
# For every saved query: generate with the model (Det, or CVAE with z = 0), compute all
# metrics; for the CVAE additionally draw S samples (sampled accuracy + diversity) and run the
# posterior (latent diagnostics). Results are cached in `results/<run>_eval.csv.gz` and
# `results/<run>_latent.json`. The CVAE's random samples use a fixed seed so evaluation is
# reproducible.

# %%
EVAL_QUERIES = QUERIES[QUERIES.protocol != "val"].reset_index(drop=True)


@torch.no_grad()
def evaluate_run(rdir, cfg=CFG, force=False):
    name = os.path.basename(rdir)
    out_csv = os.path.join(DIRS["results"], name + "_eval.csv.gz")
    out_lat = os.path.join(DIRS["results"], name + "_latent.json")
    if os.path.exists(out_csv) and os.path.exists(out_lat) and not force:
        return pd.read_csv(out_csv), json.load(open(out_lat))
    model, c = load_model(rdir)
    torch.manual_seed(999)
    frames, kl_dims, mus = [], [], []
    for proto, q in EVAL_QUERIES.groupby("protocol", sort=False):
        q = q.reset_index(drop=True)
        pool_fonts = np.sort(q.font.unique())
        pos_of = {f: i for i, f in enumerate(pool_fonts)}
        pool = G_ALL[torch.as_tensor(pool_fonts, device=DEVICE)].float().div(255)
        rows = []
        for batch in DataLoader(QueryDataset(q), batch_size=128):
            refs, ids, m, t, x = gather_batch(batch)
            fpos = torch.as_tensor([pos_of[int(f)] for f in batch["font"]], device=DEVICE)
            p = torch.sigmoid(model.predict_logits(refs, ids, m, t))
            res = {k: v.cpu().numpy() for k, v in glyph_metrics(p, x, t, fpos, pool).items()}
            res["row"] = batch["row"].numpy()
            if model.kind == "cvae":
                S = cfg.n_samples
                samp = torch.sigmoid(model.sample_logits(refs, ids, m, t, S))          # (S,B,1,64,64)
                per = [glyph_metrics(samp[i], x, t, fpos, pool) for i in range(S)]
                for k in ["mse", "iou", "ssim", "clf_acc", "retrieval", "sharpness"]:
                    res["samp_" + k] = torch.stack([d[k] for d in per]).mean(0).cpu().numpy()
                res["oracle_best_mse"] = torch.stack([d["mse"] for d in per]).min(0).values.cpu().numpy()
                pairs = list(itertools.combinations(range(S), 2))
                sb = (samp > 0.5).float()
                res["div_l1"] = torch.stack([(samp[i] - samp[j]).abs().mean((1, 2, 3)) for i, j in pairs]).mean(0).cpu().numpy()
                res["div_1miou"] = torch.stack([1 - iou(sb[i], sb[j]) for i, j in pairs]).mean(0).cpu().numpy()
                var = samp.var(0)                                                       # (B,1,64,64)
                mean_mask = (samp.mean(0) > 0.5).float()
                band = dilate(mean_mask, 2) - erode(erode(mean_mask))
                res["div_edge_frac"] = ((var * band).sum((1, 2, 3)) / var.sum((1, 2, 3)).clamp(min=1e-8)).cpu().numpy()
                # posterior diagnostics (uses x: diagnostic only)
                s, cc = model.condition(refs, ids, m, t)
                mu, logvar = model.posterior(x, s, cc)
                p_post = torch.sigmoid(model.decode(mu, s, cc))
                res["post_mse"] = ((p_post - x) ** 2).mean((1, 2, 3)).cpu().numpy()
                kl = kl_per_dim(mu, logvar)
                res["kl"] = kl.sum(1).cpu().numpy()
                if proto == "random":
                    kl_dims.append(kl.cpu()); mus.append(mu.cpu())
            rows.append(pd.DataFrame(res))
        df = pd.concat(rows).sort_values("row").reset_index(drop=True)
        frames.append(pd.concat([q.drop(columns=["ref_ids"]), df.drop(columns=["row"])], axis=1))
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "run", name)
    out.insert(1, "kind", c["kind"]); out.insert(2, "beta", c["beta"]); out.insert(3, "seed", c["seed"])
    latent = {}
    if kl_dims:
        kl_all, mu_all = torch.cat(kl_dims), torch.cat(mus)
        latent = {"kl_per_dim": kl_all.mean(0).tolist(),
                  "mu_var_per_dim": mu_all.var(0).tolist(),
                  "active_units": int((mu_all.var(0) > 0.01).sum()),
                  "kl_total": float(kl_all.sum(1).mean())}
    out.to_csv(out_csv, index=False, compression="gzip")
    json.dump(latent, open(out_lat, "w"))
    return out, latent
