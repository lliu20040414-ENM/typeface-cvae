# %% [markdown]
# ## 5. Shared building blocks and the deterministic baseline
#
# Both models share **exactly the same** reference encoder and decoder classes, so the only
# difference between them is the probabilistic latent variable *z* (and the KL term).
#
# **Glyph CNN** (used to encode each reference glyph, and in the CVAE also the target):
#
# | layer | output shape |
# |---|---|
# | input | (n, 1, 64, 64) |
# | Conv 4×4 s2 → GroupNorm → LeakyReLU | (n, 32, 32, 32) |
# | Conv 4×4 s2 → GN → LReLU | (n, 64, 16, 16) |
# | Conv 4×4 s2 → GN → LReLU | (n, 128, 8, 8) |
# | Conv 4×4 s2 → GN → LReLU | (n, 256, 4, 4) |
# | flatten → Linear | (n, 256) |
#
# GroupNorm (not BatchNorm) normalises each image on its own, so padded/empty reference slots
# and batch composition cannot change a sample's output, and train/eval behave identically.
#
# **Reference encoder** (permutation-invariant "Deep Sets" style):
# 1. each real reference glyph → Glyph CNN → (256)
# 2. concatenate the one-hot identity of *which* letter it is → (256 + 26)
# 3. small MLP φ → (256)
# 4. **masked mean** over the k real references → LayerNorm → style vector **s** ∈ ℝ²⁵⁶
#
# Why the LayerNorm? It was added after a failed first attempt: without it, ‖s‖ grew to ≈250
# during training while the target one-hot has norm 1, and the decoder learned to ignore the
# target letter entirely (it output the same "average glyph" for every letter). LayerNorm
# fixes the scale of s (‖s‖ ≈ 16) so the letter identity can compete. This is a good example
# of a scaling issue that the loss function alone does not reveal.
#
# Telling the encoder the reference's letter identity lets it separate "this is what an R
# looks like" (content) from "this is how *this font* draws an R" (style). Mean pooling makes
# **s** independent of reference order and defined for any k ≥ 1.
#
# **Decoder**: input vector → Linear → (256, 4, 4) → 4 transposed-conv layers
# (4→8→16→32→64) → (1, 64, 64) **logits** (sigmoid gives pixel probabilities).
#
# **Deterministic baseline**: `decoder([s, onehot(target)])`. Its "latent representation" is the
# deterministic code s; there is no sampling and no KL. Trained with the same reconstruction
# loss, optimiser, epochs, batch size and checkpoint-selection rule as the CVAE.

# %%
def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.GroupNorm(8, cout), nn.LeakyReLU(0.2))


def deconv_block(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.GroupNorm(8, cout), nn.ReLU())


class GlyphCNN(nn.Module):
    """(n, 1, 64, 64) image → (n, out_dim) feature vector."""

    def __init__(self, out_dim=256):
        super().__init__()
        self.convs = nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.fc = nn.Linear(256 * 4 * 4, out_dim)

    def forward(self, x):
        return self.fc(self.convs(x).flatten(1))


class RefEncoder(nn.Module):
    """k reference glyphs (+ their letter identities) → one style vector s (permutation invariant)."""

    def __init__(self, style_dim=256):
        super().__init__()
        self.cnn = GlyphCNN(style_dim)
        self.phi = nn.Sequential(nn.Linear(style_dim + 26, style_dim), nn.ReLU(), nn.Linear(style_dim, style_dim))
        # LayerNorm keeps ||s|| ≈ sqrt(256) = 16. Without it ||s|| grew to ~250 during training and
        # the decoder learned to ignore the one-hot target letter (norm 1) → same blob for every letter.
        self.norm = nn.LayerNorm(style_dim)

    def forward(self, refs, ref_ids, mask):
        B, K = mask.shape
        real = refs[mask]                                              # (n_real, 1, 64, 64)
        h = self.cnn(real)                                             # (n_real, 256)
        h = self.phi(torch.cat([h, F.one_hot(ref_ids[mask], 26).float()], 1))
        feats = torch.zeros(B, K, h.shape[1], device=h.device, dtype=h.dtype)
        feats[mask] = h                                                # scatter back to (B, K, 256)
        s = feats.sum(1) / mask.sum(1, keepdim=True).float()           # masked mean → (B, 256)
        return self.norm(s)                                            # still permutation invariant


class Decoder(nn.Module):
    """(B, in_dim) vector → (B, 1, 64, 64) logits."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 256 * 4 * 4), nn.ReLU())
        self.deconvs = nn.Sequential(deconv_block(256, 128), deconv_block(128, 64), deconv_block(64, 32),
                                     nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def forward(self, v):
        return self.deconvs(self.fc(v).view(-1, 256, 4, 4))


class DeterministicModel(nn.Module):
    """Baseline: x̂ = Decoder([s, onehot(target)]). No latent sampling, no KL."""
    kind = "det"

    def __init__(self, cfg):
        super().__init__()
        self.ref_enc = RefEncoder(cfg.style_dim)
        self.decoder = Decoder(cfg.style_dim + 26)

    def predict_logits(self, refs, ref_ids, mask, target):
        s = self.ref_enc(refs, ref_ids, mask)
        return self.decoder(torch.cat([s, F.one_hot(target, 26).float()], 1))

    def forward(self, refs, ref_ids, mask, target, x=None):
        return {"logits": self.predict_logits(refs, ref_ids, mask, target)}


# %% [markdown]
# ## 6. Conditional VAE
#
# **Intuition first.** The references and the target letter identity tell us *most* of what
# the target glyph should look like, but not everything (with one reference letter, how wide
# should the "M" be? does the "Q" tail sweep or stab?). The CVAE puts that *remaining*
# uncertainty into a small random vector z. During training an encoder that is allowed to
# **peek at the true glyph** says "here is the z that explains what the conditioning could
# not"; the KL term forces those z's to look like draws from a simple N(0, I), so that at test
# time — when there is no true glyph — we can just draw z ~ N(0, I) (or use its mean, 0).
#
# **Generative model (what we assume generated the data).** With condition
# y = (s, c), s = style vector from the references, c = onehot(target letter):
#
# $$ z \sim p(z) = \mathcal N(0, I_{32}), \qquad x \sim p_\theta(x \mid z, y) = \prod_{i=1}^{4096} \mathrm{Bernoulli}\big(x_i;\ \sigma(\mathrm{Dec}_\theta(z, s, c))_i\big) $$
#
# **Approximate posterior (encoder, training only):**
# $q_\phi(z \mid x, y) = \mathcal N\big(\mu_\phi(x,y),\ \mathrm{diag}\ \sigma^2_\phi(x,y)\big)$ with
# $[\mu, \log\sigma^2] = \mathrm{MLP}([\mathrm{GlyphCNN}(x), s, c])$.
#
# **Prior choice — standard normal vs. learned conditional prior $p_\psi(z\mid y)$.**
#
# | | standard normal N(0, I) (**chosen**) | learned conditional prior p(z\|s,c) |
# |---|---|---|
# | + | simplest; KL has one closed form; β and "posterior collapse" have a clean meaning (KL to a fixed target); test-time sampling is trivial | can express that uncertainty depends on the condition (k = 1 → broad, k = 8 → narrow); smaller train/test mismatch |
# | − | assumes the residual variation z is independent of (s, c); prior "holes" possible when β is small | an extra network; prior and posterior can co-adapt (KL becomes hard to interpret); more to explain and tune |
#
# Since the decoder *already receives s and c directly*, z only has to model residual variation,
# so the independence assumption is reasonable, and a fixed prior keeps the β ablation
# interpretable. The conditional prior is noted as an extension in the failure analysis.
#
# **Reparameterisation trick.** Sampling z ~ N(μ, σ²) is not differentiable w.r.t. μ, σ.
# Writing z = μ + σ ⊙ ε with ε ~ N(0, I) moves the randomness into ε, so ∂z/∂μ = 1 and
# ∂z/∂σ = ε and gradients flow into the encoder.
#
# **Tensor shapes (B = batch):** refs (B,8,1,64,64) → s (B,256); x (B,1,64,64) → GlyphCNN
# → (B,256); [h_x, s, c] (B,538) → MLP → μ, log σ² (B,32) each; z (B,32);
# decoder input [z, s, c] (B,314) → logits (B,1,64,64).
#
# **Train vs. test (consistency).** Training: z ~ q(z|x,y) (needs x). Test: x is unknown, so
# z ~ p(z) = N(0, I) for samples, or z = 0 (the prior mean/mode) for a single "best guess".
# This is consistent *only to the extent* that the KL term has made the posteriors, averaged
# over the data, look like N(0, I). If β is small, posteriors drift away from the prior and the
# decoder sees, at test time, z values it never saw during training — this is the central
# β trade-off we measure.
#
# Note: at inference with z = 0 the CVAE has *the same architecture* as the deterministic
# model (plus 32 constant inputs). Exp. 1 therefore isolates the effect of the **training
# objective** (latent variable + KL) rather than of network capacity.

# %%
class CVAE(nn.Module):
    kind = "cvae"

    def __init__(self, cfg):
        super().__init__()
        self.latent_dim = cfg.latent_dim
        self.ref_enc = RefEncoder(cfg.style_dim)                         # shared design with baseline
        self.target_cnn = GlyphCNN(cfg.style_dim)                        # posterior only (training)
        self.post_mlp = nn.Sequential(nn.Linear(2 * cfg.style_dim + 26, 256), nn.ReLU(),
                                      nn.Linear(256, 2 * cfg.latent_dim))
        self.decoder = Decoder(cfg.latent_dim + cfg.style_dim + 26)

    def condition(self, refs, ref_ids, mask, target):
        return self.ref_enc(refs, ref_ids, mask), F.one_hot(target, 26).float()

    def posterior(self, x, s, c):
        mu, logvar = self.post_mlp(torch.cat([self.target_cnn(x), s, c], 1)).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 10)                                 # clamp for numerical safety

    @staticmethod
    def reparameterize(mu, logvar):
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps                        # z = μ + σ ⊙ ε

    def decode(self, z, s, c):
        return self.decoder(torch.cat([z, s, c], 1))

    def forward(self, refs, ref_ids, mask, target, x):
        """Training pass: uses the ground-truth target x in the posterior."""
        s, c = self.condition(refs, ref_ids, mask, target)
        mu, logvar = self.posterior(x, s, c)
        z = self.reparameterize(mu, logvar)
        return {"logits": self.decode(z, s, c), "mu": mu, "logvar": logvar}

    def predict_logits(self, refs, ref_ids, mask, target, z=None):
        """Inference: NO access to x. z=None → prior mean z = 0."""
        s, c = self.condition(refs, ref_ids, mask, target)
        if z is None:
            z = torch.zeros(len(target), self.latent_dim, device=s.device)
        return self.decode(z, s, c)

    def sample_logits(self, refs, ref_ids, mask, target, n):
        """n samples z ~ N(0, I) for the same conditioning → (n, B, 1, 64, 64)."""
        s, c = self.condition(refs, ref_ids, mask, target)
        return torch.stack([self.decode(torch.randn(len(target), self.latent_dim, device=s.device), s, c)
                            for _ in range(n)])


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def inference_params(m):
    """Parameters used at test time (the CVAE posterior encoder is training-only)."""
    return count_params(m.ref_enc) + count_params(m.decoder)


_det, _cvae = DeterministicModel(CFG), CVAE(CFG)
print(f"Deterministic: total {count_params(_det):,}  | inference {inference_params(_det):,}")
print(f"CVAE:          total {count_params(_cvae):,}  | inference {inference_params(_cvae):,} "
      f"(posterior encoder, training-only: {count_params(_cvae) - inference_params(_cvae):,})")
# shape test on a dummy batch
_refs, _ids, _m, _t, _x = gather_batch(_b)
_out = _cvae.to(DEVICE)(_refs, _ids, _m, _t, _x)
print({k: tuple(v.shape) for k, v in _out.items()})
del _det, _cvae, _out

# %% [markdown]
# ## 7. Loss functions (conditional β-VAE objective)
#
# For one example, the **evidence lower bound** on the conditional log-likelihood is
#
# $$ \log p_\theta(x\mid y) \;\ge\; \underbrace{\mathbb E_{q_\phi(z\mid x,y)}\big[\log p_\theta(x\mid z,y)\big]}_{\text{reconstruction}} \;-\; \underbrace{\mathrm{KL}\big(q_\phi(z\mid x,y)\,\|\,p(z)\big)}_{\text{regularisation}} $$
#
# and we **minimise** $\mathcal L = \text{Recon} + \beta\cdot\text{KL}$:
#
# * **Reconstruction** = $-\log p_\theta(x\mid z,y)$ for the Bernoulli decoder = binary
#   cross-entropy between the logits and the target pixels, **summed over the 4096 pixels**,
#   estimated with **one** sample z, then **averaged over the batch**. (Pixels are grey-level
#   in [0,1] because of anti-aliasing; BCE with soft targets is the standard choice, though
#   strictly it is not a normalised likelihood for non-binary x.)
# * **KL** (closed form for two Gaussians), **summed over the 32 latent dimensions**, averaged
#   over the batch:
#   $\mathrm{KL} = \tfrac12\sum_{j=1}^{32}\big(\mu_j^2 + \sigma_j^2 - 1 - \log\sigma_j^2\big)$.
#
# **Reduction convention matters.** With sum-over-pixels and sum-over-dims, **β = 1 is exactly
# the negative ELBO**. If one instead averaged the reconstruction over pixels (÷4096) while
# summing the KL, "β = 1" would really be β = 4096 in our units. All β values in this project
# are in the sum/sum convention.
#
# **How the terms interact.** Reconstruction wants z to carry as much information about x as
# possible (it can only help to know the answer). The KL charges a price, in nats, for every
# bit of information z carries about x beyond the prior. β sets the exchange rate:
# small β → z encodes a lot → sharp training reconstructions but larger train/test mismatch;
# large β → z carries little → the decoder must rely on (s, c) → output similar to the
# deterministic model; β too large → **posterior collapse** (q = p for every dimension, KL ≈ 0,
# decoder ignores z).
#
# The deterministic baseline uses the identical reconstruction term and no KL.

# %%
def recon_loss(logits, x):
    """BCE summed over pixels, averaged over the batch (nats per glyph)."""
    return F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum((1, 2, 3)).mean()


def kl_per_dim(mu, logvar):
    """KL(N(μ, σ²) || N(0, 1)) for each latent dimension: (B, d)."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)


def compute_loss(model, out, x, beta):
    rec = recon_loss(out["logits"], x)
    if model.kind == "det":
        return rec, {"loss": rec.item(), "recon": rec.item(), "kl": 0.0}
    kl = kl_per_dim(out["mu"], out["logvar"]).sum(1).mean()
    loss = rec + beta * kl
    return loss, {"loss": loss.item(), "recon": rec.item(), "kl": kl.item()}


# %% [markdown]
# ## 8. Training pipeline
#
# Identical for every model: Adam (lr 1e-3), batch 128, the same number of epochs, gradient-norm
# clipping at 10, the same data order for the same seed. Each epoch visits every
# (training font, target letter) pair once with freshly sampled references.
#
# After each epoch we evaluate on the validation fonts:
# * `val_loss` — the training objective (CVAE: posterior z, which *sees* the target),
# * `val_gen_bce` / `val_gen_mse` — **inference-mode** generation (CVAE with z = 0, never sees
#   the target). The gap between the two is the train/test mismatch discussed in §6.
#
# **Checkpoint selection** uses `val_gen_bce` for *every* model (the quantity that matters at
# test time, and the same rule for all). Each run saves `config.json`, `history.json`,
# `best.pt` and `last.pt`; finished runs are skipped when the notebook is re-run.

# %%
def run_name(kind, beta, seed):
    return f"det_s{seed}" if kind == "det" else f"cvae_b{beta:g}_s{seed}"


def make_model(kind, cfg):
    return DeterministicModel(cfg) if kind == "det" else CVAE(cfg)


VAL_QUERIES = QUERIES[QUERIES.protocol == "val"].reset_index(drop=True)


@torch.no_grad()
def validate(model, beta):
    model.eval()
    loader = DataLoader(QueryDataset(VAL_QUERIES), batch_size=256)
    tot = {"val_loss": 0.0, "val_kl": 0.0, "val_gen_bce": 0.0, "val_gen_mse": 0.0}
    n = 0
    torch.manual_seed(12345)                                            # fixed noise for val posterior samples
    for batch in loader:
        refs, ids, m, t, x = gather_batch(batch)
        out = model(refs, ids, m, t, x)
        loss, parts = compute_loss(model, out, x, beta)
        gen = model.predict_logits(refs, ids, m, t)                     # inference mode (no x)
        b = len(t)
        tot["val_loss"] += parts["loss"] * b
        tot["val_kl"] += parts["kl"] * b
        tot["val_gen_bce"] += recon_loss(gen, x).item() * b
        tot["val_gen_mse"] += ((torch.sigmoid(gen) - x) ** 2).mean().item() * b
        n += b
    return {k: v / n for k, v in tot.items()}


def train_run(kind, beta, seed, cfg=CFG, verbose=True):
    name = run_name(kind, beta, seed)
    rdir = os.path.join(DIRS["runs"], name)
    if os.path.exists(os.path.join(rdir, "history.json")) and os.path.exists(os.path.join(rdir, "best.pt")):
        h = json.load(open(os.path.join(rdir, "history.json")))
        if len(h) >= cfg.epochs:
            if verbose:
                print(f"[skip] {name} already trained")
            return rdir
    os.makedirs(rdir, exist_ok=True)
    set_seed(seed)
    model = make_model(kind, cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    ds = TrainEpisodes(SPLIT_IDS["train"], cfg, seed)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))
    json.dump({**asdict(cfg), "kind": kind, "beta": beta, "seed": seed,
               "params_total": count_params(model), "params_inference": inference_params(model)},
              open(os.path.join(rdir, "config.json"), "w"), indent=1)
    history, best = [], float("inf")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, sums, nb = time.time(), {"loss": 0.0, "recon": 0.0, "kl": 0.0}, 0
        for batch in loader:
            refs, ids, m, t, x = gather_batch(batch)
            out = model(refs, ids, m, t, x)
            loss, parts = compute_loss(model, out, x, beta or 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            for k in sums:
                sums[k] += parts[k]
            nb += 1
        rec = {"epoch": epoch, **{"train_" + k: v / nb for k, v in sums.items()}, **validate(model, beta or 0.0),
               "time_s": time.time() - t0}
        history.append(rec)
        if rec["val_gen_bce"] < best:
            best = rec["val_gen_bce"]
            torch.save(model.state_dict(), os.path.join(rdir, "best.pt"))
        torch.save(model.state_dict(), os.path.join(rdir, "last.pt"))
        json.dump(history, open(os.path.join(rdir, "history.json"), "w"), indent=1)
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs):
            print(f"{name} ep{epoch:3d} train {rec['train_loss']:.1f} (kl {rec['train_kl']:.1f}) | "
                  f"val {rec['val_loss']:.1f} gen_bce {rec['val_gen_bce']:.1f} mse {rec['val_gen_mse']:.4f} "
                  f"| {rec['time_s']:.1f}s")
    return rdir


def load_model(rdir, which="best"):
    c = json.load(open(os.path.join(rdir, "config.json")))
    model = make_model(c["kind"], CFG).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(rdir, which + ".pt"), map_location=DEVICE))
    model.eval()
    return model, c
