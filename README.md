# Physics-Informed ML for Radiometal–Chelator Thermodynamic Stability

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Code and data for:**
> Kang K, Yoo J, Kim J, Lee D. *Physics-Informed Machine Learning for Thermodynamic
> Stability Constants of Theranostic Radiometal–Chelator Complexes: Multi-Temperature
> Prediction via Physics-Constrained Van't Hoff Neural Networks.*
> *Chemical Science* (submitted, 2026).

**Contact:** dlee32@kma.ac.kr | **Grant:** NRF RS-2023-00245928

---

## Overview

This repository provides the complete data and analysis pipeline for predicting
thermodynamic stability constants (log *K*₁) of radiometal–chelator complexes
used in targeted radionuclide therapy (TRT) and PET theranostics.

**Key results (A2 GBM+DFT model):**
- *R*² = 0.831 ± 0.169 (RMSE = 2.35 ± 0.93 log units)
- 95% CI: [0.816, 0.878]; seeds = 7; 5-fold CV × 35 folds total
- Dataset: 140 conditional log *K*₁ values (14 metals × ≤14 chelators, *T* = 25 °C, *I* = 0.1 M)
- DFT cross-validation: Spearman ρ = 0.81, *p* = 0.015 (DOTA series, *n* = 8)

---

## Repository Structure

```
├── analysis_main.py          # Main pipeline (Code S1) — reproduces all figures/tables
├── requirements.txt
├── .gitignore
└── data/
    ├── logK1_dataset.csv             # 140 conditional stability constants (Table S2)
    ├── metal_descriptors.csv         # Metal-level descriptors (Table S1)
    ├── chelator_descriptors.csv      # Chelator-level descriptors (Table S1)
    ├── dft_eint.csv                  # DFT interaction energies Eint (22 pairs)
    ├── multitemp_itc.csv             # ITC thermodynamic data ΔH°/ΔS° (12 pairs, Table S3)
    ├── validation_bond_lengths.csv   # DFT geometry validation vs X-ray (Table S9)
    └── validation_eint_crossstudy.csv # Eint vs logK1 cross-study (Table S10)
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/radiometal-chelator-logK.git
cd radiometal-chelator-logK

# 2. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 3. Run full pipeline (generates all figures and tables)
python analysis_main.py

# 4. Skip figure generation (faster)
python analysis_main.py --no-figures
```

---

## Dataset Description

### `data/logK1_dataset.csv` — 140 entries

| Column | Description |
|--------|-------------|
| `metal` | Metal ion symbol |
| `chelator` | Chelator abbreviation |
| `logK1` | Conditional stability constant (log units, *T* = 25 °C, *I* = 0.1 M) |
| `source_type` | `Exp` = experimentally measured; `Est` = LFER-estimated |
| `reference` | Primary literature source |

**57 Exp** (potentiometry/ITC/spectrophotometry) + **83 Est** (LFER: linear free-energy
relationship anchored to the NIST Critical Stability Constants Database).

### `data/dft_eint.csv` — DFT Interaction Energies

Two sources:
- **Kim2026molpharm** (TPSSh/def2-TZVP//CPCM, ORCA 5.0.3): 15 pairs
- **ThisWork** (B3LYP-D3(BJ)/def2-TZVP//CPCM, ORCA 5.0): 7 pairs

Eint convention: more negative = stronger chelation.
Category thresholds (Kim et al.): Preferred ≤ −3.0 eV; Moderate −3.0 to −1.5 eV; Not preferred > −1.5 eV.

---

## Models

| ID | Description | Features | *R*² | RMSE |
|----|-------------|----------|------|------|
| A0 | Ridge Regression (baseline) | 11 physics | 0.603 | 3.71 |
| A1 | GBM (physics features) | 11 physics | 0.774 | 2.79 |
| **A2** | **GBM + DFT *E*int** | **12 (+ DFT)** | **0.831** | **2.35** |
| A3 | Ensemble (GBM+RF+XGB) | 12 (+ DFT) | 0.841 | 2.26 |
| A4 | Physics-constrained VH-NN | 12 + T(K) | 0.812 | 2.58 |

A2 selected as primary model for SHAP interpretability and inverse design.
A4 used for multi-temperature prediction (37–95 °C clinical range).

---

## Physics Descriptors (11 features)

| Descriptor | Type | Source |
|------------|------|--------|
| Ionic radius (Å) | Metal | Shannon (1976) |
| HSAB hardness η (eV) | Metal | Pearson (1963) |
| Charge | Metal | IUPAC |
| Coordination number | Metal | Literature |
| Donor N | Chelator | Ligand structure |
| Donor O | Chelator | Ligand structure |
| Total donors | Chelator | Ligand structure |
| Ring size | Chelator | Ligand structure |
| Is macrocyclic | Chelator | Ligand structure |
| Size mismatch (Å) | Metal–chelator | Computed |
| Cavity volume (Å³) | Chelator | DFT (this work + Kim2026molpharm) |
| log *K*₁(EDTA ref) | Metal–chelator | NIST database (LFER anchor) |
| *E*int (eV) \[DFT\] | Metal–chelator | ORCA 5.0 B3LYP-D3/def2-TZVP//CPCM |

---

## Key Findings

**SHAP feature importance** (A2 GBM+DFT):
- Primary (>0.30): log *K*₁(EDTA ref) = 0.396
- Secondary (0.10–0.30): size mismatch = 0.149, cavity volume = 0.131
- Validates HSAB/LFER thermodynamic framework quantitatively

**LOMO-CV three-tier framework:**
- Interpolation (*R*² ≥ 0.6): La³⁺, Ac³⁺, Y³⁺
- Partial (0 ≤ *R*² < 0.6): Pb²⁺
- OOD (*R*² < 0): In³⁺, Lu³⁺, Sc³⁺, Bi³⁺, Ga³⁺, Cu²⁺, Ba²⁺

**Inverse design top candidate:** Hydroxamate-macrocyclic hybrid
Predicted log *K*₁ = 26.0 [24.0, 28.0] — exceeds DOTA-Lu clinical benchmark (25.0)
*Synthesis and characterization currently in preparation.*

---

## Reproducibility

All stochastic components use seeds = {0, 1, 2, 3, 4, 5, 42}.
To verify:
```bash
python analysis_main.py --seed-check
```

Computational environment: Python 3.10, Ubuntu 22.04.
VH-NN training: NVIDIA A100 GPU (optional; CPU training also supported, ~3× slower).

---

## Citation

```bibtex
@article{kang2026radiometal,
  title   = {Physics-Informed Machine Learning for Thermodynamic Stability
             Constants of Theranostic Radiometal-Chelator Complexes},
  author  = {Kang, Ku and Yoo, Jin and Kim, Jeongyun and Lee, Dongyoul},
  journal = {Chemical Science},
  year    = {2026},
  note    = {submitted}
}
```

**Prior companion study (DFT Eint validation data):**
```bibtex
@article{kim2026molpharm,
  title   = {Rational Selection of Chelators for Radiometal-Based Theranostics
             via DFT Interaction Energy Analysis},
  author  = {Kim, Jeongyun and Kang, Ku and Yoo, Jin and Lee, Dongyoul},
  journal = {Molecular Pharmaceutics},
  year    = {2026},
  doi     = {10.1021/acs.molpharmaceut.5c01955}
}
```

---

## License

MIT License. Data derived from literature sources retain their original citations
as listed in `data/logK1_dataset.csv`. See `LICENSE` for details.
