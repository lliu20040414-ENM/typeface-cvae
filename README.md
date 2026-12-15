# Completing a Typeface from a Handful of Letters: A Controlled Comparison of Conditional VAEs and Deterministic Encoder–Decoders

## Project for ENM 5310 Data-driven Modeling and Probabilistic Scientific Computing, Fall 2026

### Lucy Liu<sup>1</sup>

## Abstract:
<em>Letters within a typeface share visual characteristics such as stroke thickness, proportions, and serif shapes. This study investigates whether a neural network can learn these characteristics from a few reference letters and generate the remaining uppercase letters of an unseen typeface. We compare a conditional variational autoencoder (CVAE) with a deterministic encoder–decoder with the same architecture and training setup to isolate the contribution of the latent variable. The dataset contains 422 Google Fonts families, and the models are evaluated on 43 fonts never seen during training, using 1, 2, 4 and 8 reference letters. Performance is assessed through pixel accuracy (MSE, IoU, SSIM), legibility, style consistency, and latent-space behaviour. Two ablation studies vary the number of reference letters and the KL regularisation weight (β ∈ {0.1, 1, 4}) to measure their effect on these metrics. All experiments are repeated across five random seeds. The deterministic model outperformed every CVAE configuration, generating the correct letter 96% of the time compared with 83% for the best CVAE (p < 0.01). Analysis shows the CVAE learned to rely on its latent code and ignore the reference letters, which are the only information available at test time. Increasing β reduced this effect, and for the deterministic model two reference letters gave most of the achievable improvement.</em>

<sub><sup>1</sup> University of Pennsylvania, Philadelphia, PA, USA</sub>

### [Project paper (PDF)](paper/ENM5310_Typeface_Completion_CVAE.pdf)

## Repository layout

```
notebooks/FontCVAE_Colab.ipynb   the whole project as one Google Colab notebook (sections 1–15)
src/part1_setup_data.py          environment, font download, rendering, train/val/test split, episodes
src/part2_models_train.py        deterministic encoder–decoder, CVAE, β-weighted ELBO, training loop
src/part3_eval.py                metrics (MSE, IoU, SSIM, letter accuracy, font retrieval, style, latent diagnostics)
src/part4_experiments.py         20 training runs, statistics, tables, figures, failure analysis
build_notebook.py                rebuilds the notebook from src/
fig/                             figures shown below
paper/                           project paper
```

The notebook and the `src/` files contain the same code: `src/` is the notebook split into plain Python files, and `build_notebook.py` reassembles them.

## Running the code

### Google Colab (recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lliu20040414-ENM/typeface-cvae/blob/main/notebooks/FontCVAE_Colab.ipynb)

1. Click **Open in Colab** above (or open `notebooks/FontCVAE_Colab.ipynb` from GitHub in [Google Colab](https://colab.research.google.com/)).
2. Runtime → Change runtime type → **T4 GPU**.
3. Leave `PRESET = "debug"` (first code cell, section 1) and choose Runtime → Run all. Approve the Google Drive mount when asked. The debug preset (about 50 fonts, 8 epochs, 2 seeds) checks that every stage works in a few minutes. Its numbers are only a smoke test, not the paper's results.
4. Set `PRESET = "full"` and run all again to reproduce the paper: 422 fonts, 4 models × 5 seeds = 20 runs of 50 epochs, about 131 minutes of training on a T4.

The notebook downloads the fonts from the public [Google Fonts repository](https://github.com/google/fonts) itself, so no separate dataset download is needed. Outputs are written to `MyDrive/font_cvae/<preset>/` on Google Drive: `figures/`, `results/table*.csv` and `runs/<run>/` (config, training history and checkpoints). If Colab disconnects, run all again: finished runs and evaluations are skipped.

### Locally

Requires Python 3.9 or newer. A GPU is optional: the debug preset also runs on a CPU or an Apple-silicon Mac.

```bash
git clone https://github.com/lliu20040414-ENM/typeface-cvae.git
cd typeface-cvae
pip install -r requirements.txt
```

Run the whole pipeline as one script (use `FONTCVAE_PRESET=full` for the full experiment):

```bash
cat src/part*.py > fontcvae_all.py
FONTCVAE_PRESET=debug MPLBACKEND=Agg python fontcvae_all.py
```

Outputs are written to `font_cvae_work/<preset>/` inside the repository folder (same layout as on Drive). Set `FONTCVAE_ROOT=/some/path` to put them elsewhere. The debug preset takes about 11 minutes on an Apple-silicon laptop and produces every figure and table. When run as a script, matplotlib prints "FigureCanvasAgg is non-interactive" warnings; these are harmless (the figures are still saved).

### Where each figure and table of the paper comes from

| Paper | Notebook section | Output file (in `figures/` or `results/`) |
|---|---|---|
| Figure 1 | §3 | `fig01_dataset_examples.png` |
| Figure 2 | §3 | `fig01b_data_quality.png` |
| Table I | §12 | `table1_main_k4.csv`, significance in `table2_significance_k4.csv` |
| Figure 3 | §13 | `fig03_side_by_side.png` |
| Table II | §14 | printed by `print_findings()` ("MSE by k"); same data as `fig05_vs_k.png` |
| Figure 4 | §13 | `fig05_vs_k.png` |
| Table III | §14 | `table7_reference_structure.csv` |
| Table IV | §12 | `table4_latent_diversity.csv` |
| Figure 5 | §13 | `fig06_vs_beta.png` |
| Figure 6 | §13 | `fig08_diversity.png` |
| Figure 7 | §13 | `fig10_failure_cases.png` |

The notebook also saves extra figures and tables that are not in the paper (loss curves, KL per latent dimension, per-category and per-letter breakdowns).

## Main results (k = 4 references, 43 unseen test fonts, mean ± std over 5 seeds)

| Model | MSE ↓ | Letter accuracy ↑ | Font retrieval ↑ |
|---|---|---|---|
| Deterministic | **0.0246 ± 0.0002** | **0.963 ± 0.012** | **0.519 ± 0.020** |
| CVAE β = 0.1, z = 0 | 0.0726 ± 0.0014 | 0.064 ± 0.020 | 0.028 ± 0.005 |
| CVAE β = 1, z = 0 | 0.0627 ± 0.0020 | 0.234 ± 0.160 | 0.046 ± 0.013 |
| CVAE β = 4, z = 0 | 0.0436 ± 0.0046 | 0.834 ± 0.061 | 0.262 ± 0.050 |

## Completion Example

References (blue), ground truth, deterministic model, CVAE at z = 0 and CVAE samples, for unseen test fonts with k = 4 references.

![Completions](fig/completions.png)

### Ablation: Number of Reference Letters

![Performance vs number of references](fig/vs_num_references.png)

### Ablation: KL Weight β

![Performance vs beta](fig/vs_beta.png)
