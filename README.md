# Adversarial Robustness on CIFAR-10 via PGD-based Adversarial Training

Authors: Ayouba Deba
Date: December 2025

This repository trains a **CNN on CIFAR-10 to resist adversarial attacks**:
FGSM and PGD ($\ell_\infty$) attacks are implemented from scratch, the network
is trained with **PGD adversarial training** (Madry et al.), and a sweep over
the perturbation radius $\varepsilon$ quantifies the
**robustness/accuracy trade-off**.

Headline result: the final model (PreAct ResNet-18, half width) keeps
**44.7% accuracy under a 20-step PGD attack at $\varepsilon = 8/255$**
(74.5% clean), where the undefended baseline provided with the assignment
(~53% clean) collapses under the same attack. Full tables under
[Results](#results).

| Deliverable | Where |
|---|---|
| ResNet + FGSM/PGD attacks + PGD-AT loop | `model.py` (`Net`, `fgsm_attack`, `pgd_attack`, `train_adversarial`) |
| Trained robust checkpoint | `models/default_model.pth` |
| $\varepsilon$ sweep + plots | `model.py --hparam-sweep`, `figures/`, `results/` (CSV histories) |
| Official evaluation script (unmodified) | `test_project.py` |

## Installation

```bash
pip install -r requirements.txt
```

CIFAR-10 (50k train / 10k test, 32x32, 10 classes) is downloaded automatically
to `./data/` on first run.

## Quick start

```bash
# Evaluate the shipped model under clean / FGSM / PGD
python3 model.py

# Official grading path: natural accuracy on the validation subset (77.3%)
python3 test_project.py .
```

Retrain from scratch (~20 epochs of PGD training, needs a GPU):

```bash
python3 model.py --force-train --epochs 20 --eps 0.0314
```

Reproduce the $\varepsilon$ sweep and regenerate the trade-off plots:

```bash
python3 model.py --hparam-sweep
```

## Method

### Architecture and training setup

PreAct ResNet-18 at half width (4 stages of 2 pre-activation residual blocks,
widths 32-64-128-256, ~2.8M params — the original 2-conv/3-FC baseline is kept
in git history). Data augmentation: random crop (padding 4) + horizontal flip,
inputs in $[0,1]$. Optimizer: SGD (lr 0.1, momentum 0.9, weight decay 5e-4)
with MultiStepLR decay (×0.1 at 1/2 and 3/4 of training), 25 epochs.

### Attacks

**FGSM** — one signed gradient step:
$x_{adv} = \mathrm{clip}_{[0,1]}\big(x + \varepsilon \cdot \mathrm{sign}(\nabla_x \ell(f(x), y))\big)$

**PGD** — $T$ iterative steps of size $\alpha$, projected on the
$\ell_\infty$ ball of radius $\varepsilon$, from a random start:
$x_{t+1} = \Pi_{B_\varepsilon(x_0)}\big(x_t + \alpha \cdot \mathrm{sign}(\nabla_x \ell(f(x_t), y))\big)$

Training uses $T = 7$ steps; evaluation uses $T = 20$ (10 for the sweep).

### PGD adversarial training

Each batch is replaced by its PGD adversarial counterpart
($\varepsilon = 8/255$, $\alpha = 2/255$, 7 steps) generated against the
current model, before the SGD update — the min-max formulation of Madry et al.
Training logs adversarial train accuracy plus clean/FGSM/PGD test accuracy per
epoch (CSV in `results/`).

## Results

Final model (PreAct ResNet-18/2) — 25 epochs of PGD-AT, full CIFAR-10 test set:

| Attack | Accuracy |
|---|---|
| None (clean) | 74.5% |
| FGSM ($\varepsilon = 8/255$) | 49.5% |
| **PGD ($\varepsilon = 8/255$, 20 steps)** | **44.7%** |

For reference, the original 2-conv/3-FC ConvNet (`git log` — replaced by the
ResNet above) reached 54.4/35.5/33.7% clean/FGSM/PGD under the same protocol:
BatchNorm plus residual connections is worth ~20 points of clean accuracy and
~11 points of PGD accuracy at equal $\varepsilon$ and step budget.

$\varepsilon$ sweep from the original ConvNet (10 epochs each; evaluation PGD
uses 10 steps and the training $\varepsilon$) — kept as a qualitative
reference for the robustness/accuracy trade-off, not re-run on the ResNet:

| Training $\varepsilon$ | Clean | FGSM | PGD |
|---|---|---|---|
| 4/255 | 58.9% | 43.7% | 42.9% |
| 8/255 | 50.2% | 32.7% | 31.8% |
| 12/255 | 41.3% | 26.3% | 25.4% |

**Key findings:**

- **Architecture matters as much as the defense**: swapping the plain ConvNet
  for a PreAct ResNet-18 at half width (BatchNorm + skip connections, same
  PGD-AT recipe) gains ~20 points of clean accuracy and ~11 points of PGD
  accuracy at $\varepsilon = 8/255$ — architecture and adversarial training
  are complementary levers, not substitutes.
- **The trade-off is roughly linear in the budget** (ConvNet sweep): each
  +4/255 of training $\varepsilon$ costs ~8-9 points of clean accuracy.
  $\varepsilon = 4/255$ scores best but against a weaker attacker;
  $\varepsilon = 8/255$ is kept as the standard robustness regime.
- **No robust overfitting within 25 epochs** (cf. Rice et al.): clean and PGD
  accuracies are still improving at the end; the clean/adversarial gap
  (74% vs 45%) reflects the attack budget rather than overfitting.
- Adversarial perturbations are **invisible but semantically devastating** —
  see the clean vs. adversarial grids in `figures/`.

## Structure

```
├── model.py                  # Net, attacks, PGD-AT loop, evaluation, plots, sweep
├── test_project.py           # official evaluation script (unmodified)
├── models/default_model.pth  # final PGD-trained weights
├── results/                  # per-epoch training histories (CSV)
├── figures/                  # curves, adversarial examples, sweep plots
├── report.pdf                # full write-up
└── presentation.pdf          # slides
```

## References

- Goodfellow, Shlens, Szegedy. "Explaining and Harnessing Adversarial
  Examples", ICLR 2015.
- Madry et al. "Towards Deep Learning Models Resistant to Adversarial
  Attacks", ICLR 2018.
- Rice, Wong, Kolter. "Overfitting in Adversarially Robust Deep Learning",
  ICML 2020.
