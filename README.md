# geo-brain-fm

Lightweight, training-free geometric fixes for EEG and MEG foundation models (`UBM`, `REVE`, `CBraMod`, `LaBraM`).

Python 3.10+ · MIT License · Core alignment is pure NumPy/SciPy (PyTorch optional)

## Why this exists

Pretrained brain foundation models look great on standard benchmarks, right up until you put them on messier real recordings. While stress-testing Meta's [Universal Brain Model (UBM)](https://huggingface.co/facebook/universal-brain-base) alongside `REVE`, `CBraMod`, and `LaBraM`, we kept hitting three simple geometry problems:

1. **Shift an EEG cap by 1 cm, and Meta UBM can drop to coin-flip accuracy.** UBM encodes 3D electrode positions with sinusoidal frequencies whose shortest wavelength is just `6.25 mm` (`576°/cm` phase wrap). Even normal cap placement drift or real 3D-digitized electrode coordinates scramble those high-frequency phases.
2. **Put a new person in the chair, and cross-subject accuracy drops.** Standard whitening (PCA or Cholesky) normalizes channel covariances, but it rotates channels away from their real 3D scalp positions — confusing models that care about sensor geometry.
3. **Decode MEG with flat channel mean-pooling, and opposite magnetic poles cancel out.** Tangential MEG dipoles have opposite signs on opposite sides of the source; plain averaging washes them out toward chance.

`geo-brain-fm` packages the three small, drop-in fixes that actually held up across unseen subjects and datasets — no backbone retraining required.

![Cap-shift protection on Meta UBM-base and label-free ZCA alignment across 4 Brain FMs](assets/overview.png)

## Install

```bash
# Core alignment & fusion (pure NumPy + SciPy, no GPU needed)
pip install git+https://github.com/YichengDraw/geo-brain-fm.git

# With PyTorch modules (Auto-Sigma, spherical-harmonic pooling, ridge readout)
pip install "geo-brain-fm[torch] @ git+https://github.com/YichengDraw/geo-brain-fm.git"

# With Meta Universal Brain support
pip install "geo-brain-fm[ubm] @ git+https://github.com/YichengDraw/geo-brain-fm.git"
```

## Quick start

### 1. Cross-subject EEG alignment (works with UBM, REVE, CBraMod, LaBraM)

Use symmetric Riemannian whitening (`SymmetricAIRMAligner`) on each person's unlabeled EEG before passing windows into your model. Because it picks the unique whitening matrix closest to the identity, each channel stays anchored to its real 3D scalp location. It is scale-invariant (works directly on Volts or microvolts) and works with as little as ~16–60 s of unlabeled calibration windows (`causal_n_windows`).

```python
from geo_brain_fm import SymmetricAIRMAligner

# X: (N_windows, C_channels, T_samples), subjects: (N_windows,)
aligner = SymmetricAIRMAligner()
X_aligned = aligner.fit_transform_grouped(X, subjects, causal_n_windows=16)
```

For `REVE`, clip to `[-15, 15]`; for `CBraMod` / `LaBraM`, scale by `0.25` and clip to `[-20, 20]` (or use `GeoBrainRecipe.prepare_sensors`).

### 2. Cap-shift protection for Meta UBM (`Auto-Sigma`)

`GeoBrainFMAdapter` compares incoming 3D electrode coordinates against your training montage. When sensors match the standard cap (`< 1.5 mm` RMS), it stays completely off (`0.0%` loss). When sensors shift, it analytically damps only the fragile high-frequency Fourier bands (`exp(-0.5 * (w * sigma)^2)`) and routes to a matched damped linear head in a single forward pass:

```python
import universal_brain as ub
from geo_brain_fm import GeoBrainFMAdapter, FrozenRidgeHead

enc = ub.load_encoder("facebook/universal-brain-base", device="eeg").cuda().eval()

# Fit two lightweight linear heads on your training split: clean (0 mm) and damped (10 mm)
enc_clean = GeoBrainFMAdapter(enc, fourier_sigma_m=0.0).cuda().eval()
enc_damped = GeoBrainFMAdapter(enc, fourier_sigma_m=0.010).cuda().eval()
head_clean = FrozenRidgeHead.fit(z_train_clean, y_train, alpha=100.0).cuda()
head_damped = FrozenRidgeHead.fit(z_train_damped, y_train, alpha=100.0).cuda()

# At inference, Auto-Sigma routes clean vs shifted montages automatically
adapter = GeoBrainFMAdapter(enc, reference_positions=train_pos).cuda().eval()
logits = adapter.forward_with_heads(x_test, pos_test, head_clean, head_damped)
```

### 3. Dipole-preserving MEG readout for Meta UBM

Replace flat channel mean-pooling with spherical-harmonic multipole pooling (monopole + dipole + quadrupole, degrees 0–2). On `UBM-base` (12 layers, width 768), this also enables Layer-1+ register-token knockout automatically:

```python
enc_meg = ub.load_encoder("facebook/universal-brain-base", device="meg").cuda().eval()
meg_adapter = GeoBrainFMAdapter(enc_meg, regime="meg_dipole_preserving").cuda().eval()
features = meg_adapter(x_meg, pos_meg)  # shape: (batch, 9 * 768)
```

## Summary of verified results

All numbers are subject-disjoint balanced accuracy (frozen backbone + linear probe unless noted):

| Fix | Benchmark | Baseline | With `geo-brain-fm` | Change |
| --- | --- | ---: | ---: | ---: |
| **Auto-Sigma** (`UBM-base`) | NeuralBench EEGMAT · clean | `79.9%` | `79.9%` | `0.0 pp` |
| **Auto-Sigma** (`UBM-base`) | NeuralBench EEGMAT · 1 cm / 2 cm jitter | `49.8%` / `50.0%` | `79.4%` / `75.3%` | **`+29.6` / `+25.2 pp`** |
| **Auto-Sigma** (`UBM-base`) | NeuralBench EEGMAT · 1 cm / 2 cm cap shift | `57.6%` / `51.3%` | `73.7%` / `69.7%` | **`+16.0` / `+18.4 pp`** |
| **Auto-Sigma** (`UBM-base`) | Blind P300 (`ds007056`, N=45) · clean / 1 cm | `67.3%` / `59.6%` | `67.3%` / `66.5%` | `0.0` / **`+6.9 pp`** |
| **Auto-Sigma** (`UBM-base`) | Real 3D Polhemus (`ds003690`, N=75)* | `60.7%` | `62.4%` | `+1.7 pp` (partial) |
| **Symmetric ZCA** (4 FMs) | Dreyer MI (`N=60`, 4–40 Hz) · UBM / REVE / CBraMod / LaBraM | `61.3` / `57.3` / `55.1` / `51.2%` | `66.2` / `64.1` / `57.8` / `54.4%` | **`+2.7` to `+6.8 pp`** |
| **Symmetric ZCA** (4 FMs) | BNCI 2014-001 MI (`N=9`, 4-class) · 4 FMs | `29.4%`–`41.0%` | `34.2%`–`47.1%` | **`+4.2` to `+6.6 pp`** |
| **Symmetric ZCA** (4 FMs) | EEGMAT arithmetic (`N=36`) · 4 FMs | `66.4%`–`75.9%` | `81.7%`–`91.3%` | **`+11.6` to `+15.4 pp`** |
| **MEG Multipole + KO** (`UBM-base`) | NeuralBench MEG audiovisual (1 subject) | `25.3%` | `47.4%` | **`+22.1 pp`** |
| **MEG Register KO** (`UBM-base`) | 306-ch SQUID-MEG vowels (`N=20`) | `27.7%` | `29.8%` | **`+2.1 pp`** (18/20 subj) |

*\*On `ds003690` (75 subjects with real Polhemus 3D scans averaging 10.2 mm RMS from the template), template coordinates score `65.4%`; passing real 3D coordinates drops vanilla UBM to `60.7%` (`-4.7 pp`), and `Auto-Sigma` catches 84% of subjects and recovers part of the gap (`62.4%`).*

## Good to know (when NOT to use what)

- **Don't whiten between-subject clinical diagnosis** (e.g., dementia or patient screening): differences in spatial covariance across people are part of the signal. Per-subject whitening drops `UBM-base` from `54.0%` to `51.6%` on `ds004504` (88 patients). Use `get_regime_policy(modality="eeg", target="between_subject")` to keep it off.
- **Don't whiten MEG:** magnetic fields don't suffer skull volume conduction like scalp EEG. Use `regime="meg_dipole_preserving"` instead.
- **Per-subject alignment beats global whitening:** `SymmetricAIRMAligner` shines when fitted on each new person's unlabeled windows (even 16–60 s). A single global whitener fitted only on training subjects gave mixed or negative results on evoked ERP tasks (`ds003690` Go/No-Go).
- **Use paired heads with `Auto-Sigma`:** damping the encoder alone without a matching damped readout head will not recover accuracy on shifted caps.
- **Quick benchmark tip for `Dreyer2023A`:** always bandpass-filter to `4–40 Hz`. On raw `0.1–75 Hz`, a trivial per-channel DC mean gets `~70%` (`57/60` subjects above chance) from horizontal eye-gaze drift (`49.6%` after `4–40 Hz`).

## Examples & CLI

- [`examples/quickstart_alignment.py`](examples/quickstart_alignment.py) — runnable pure-NumPy demo of `SymmetricAIRMAligner` (CPU, <1 s)
- [`examples/quickstart_ubm_autosigma.py`](examples/quickstart_ubm_autosigma.py) — Meta UBM `Auto-Sigma` + MEG multipole example
- [`examples/inspect_ubm_wavelength.py`](examples/inspect_ubm_wavelength.py) — 15-line check printing UBM's `6.25 mm` spatial Fourier wavelength directly from Hugging Face weights

```bash
# Inspect default regime settings from the CLI
geo-brain-fm meg_dipole_preserving --depth 12 --width 768

# Run unit tests
pip install -e ".[dev]"
pytest -q && ruff check .
```

## License

Code in this repository is released under the [MIT License](LICENSE). Pretrained Meta Universal Brain weights are distributed by Meta under CC BY-NC 4.0.
