# Patient-Specific Parameter Estimation in the Epileptor Model: A Comparative Optimization Study

Internship project at the **Cognitive Brain Dynamics Lab, National Brain Research Centre (NBRC)**
Author: **Arpit Singh** | Supervisor: **Prof. Arpan Banerjee** | Report date: 21 September 2026

---

## Overview

About a third of people with epilepsy continue to have seizures despite medication. For these drug-resistant patients, surgery is the main route to seizure freedom, but it only works if the **epileptogenic zone (EZ)** is localized correctly, which is hard even with invasive stereo-EEG (sEEG).

Patient-specific whole-brain modeling (the "Virtual Epileptic Patient") combines a structural connectome with a local neural-mass model, the **Epileptor**, at every brain region. The difficulty is the inverse problem: estimating **34 hidden parameters** (a 29-region excitability map `x0` plus five global scalars: `K`, `Iext1`, `Iext2`, `τ0`, `τ2`) from noisy, partially observed sEEG.

This project builds a patient-specific **TVB-Epileptor** pipeline for one drug-resistant epilepsy patient (106 sEEG channels reduced to 29 brain regions via CT/T1 co-registration and AAL atlas parcellation) and **compares six structurally different parameter-estimation methods** on the same data.

![Overview of the framework](assets/framework_overview.png)

## The six methods

| # | Method | Type |
|---|--------|------|
| 1 | Adam + backpropagation through time (BPTT) on an RK4 rollout | Local, gradient-based |
| 2 | L-BFGS + BPTT on the same rollout | Local, gradient-based (curvature) |
| 3 | 1D-CNN parameter-regression network ("ParameterNet") | Amortized regression |
| 4 | Physics-Informed Neural Network (PINN) with a SIREN state representation | Mesh-free, physics-residual |
| 5 | Graph neural network prior + Neural ODE (adjoint method) | Structural prior + exact ODE |
| 6 | CMA-ES / Differential Evolution with bifurcation and graph-Laplacian priors | Global, gradient-free |

All methods share the same inputs (29×29 connectome, 29-channel z-scored sEEG), the same RK4 forward simulator (where applicable) and the same loss (normalized MSE + correlation on the simulated `x1` signal).

## Pipeline

Raw sEEG → preprocessing → source mapping (CT/T1 + AAL) → TVB-Epileptor model → optimization (6 methods) → simulation → validation

![Methodology pipeline](assets/pipeline.png)

Preprocessing includes band-pass filtering (0.01–250 Hz), notch filters at 60/120/180/240 Hz, bad-channel removal, regional averaging (106 channels to 29 regions), spike suppression, and selection of a 120 s interictal segment.

## Key results

No single method dominated every criterion.

| Method | Mean deviation from literature values (τ0, Iext1, Iext2, τ2) | Regions with x0 > −2.05 | Best-sim Pearson r | Runtime |
|--------|------|------|------|------|
| 1. Adam | 0.97% | 0 / 29 | 0.879 | 67.2 h |
| 2. L-BFGS | 0.88% | 0 / 29 | 0.956 | 74.4 h |
| 3. CNN | 10.67% | 12 / 29 | 0.894 | 52.8 h |
| 4. PINN | 20.8% | 29 / 29 | 0.883 | 18.0 h |
| 5. GNN + Neural ODE | 5.35% | 0 / 29 | 0.882 | 79.2 h (20 initial conditions only) |
| 6. Gradient-free | 9.6% | 0 / 29 | 0.956 | 60.0 h |

Main findings:

- **Adam and L-BFGS** gave parameters closest to literature values, but at high computational cost; L-BFGS estimates of `τ0` were statistically inconsistent.
- **The gradient-free optimizer** offered the best balance of internal consistency and runtime, but depends heavily on the quality of its prior.
- **The PINN** was by far the fastest to train, but deviated most from literature values and labelled all 29 regions as epileptogenic, which looks over-inclusive rather than sharper.
- **The CNN and GNN + Neural ODE** produced near-uniformly saturated regional correlation matrices (edges surviving at |r| > 0.95), raising concern about limited region-to-region discriminability.
- All methods reproduced fast (beta/gamma) activity reasonably well but underestimated alpha power and slow delta/theta dynamics.
- **Optimizer choice materially changes the inferred epileptogenic network**, so it should be reported as an explicit variable in patient-specific epilepsy modeling.

Runtimes were measured on an Intel Core i9-14900K, NVIDIA RTX A5000 (24 GB), 64 GB RAM. Runtimes are not strictly comparable because the number of epochs and initial conditions differed for Methods 2 and 5.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── src/                     # code for preprocessing, simulation and the six methods
├── notebooks/               # analysis notebooks (if any)
├── data/
│   ├── atlas/               # averaged / template connectivity files (*_avg, region labels)
│   └── subject/        # patient-specific connectivity, electrode positions, gain matrix
├── results/                 # figures and summary tables
├── docs/
│   └── report.pdf           # full internship report
└── assets/                  # images used in this README
```

> Adjust this tree to match the final layout of the repository.

## Data

- **Subject:** single patient (ID `LL35`), interictal resting-state sEEG, Day 1 Clip 3, 512 Hz, 106 contacts on 11 electrode rods.
- **Imaging:** T1-weighted MRI and post-implant CT, co-registered in 3D Slicer; electrode contacts mapped to the AAL3v1 1 mm atlas.
- **Connectivity:** subset of The Virtual Brain (TVB) default 76-region connectome, reduced to 29 × 29 regions.
- **Provided files:** connectivity weights, tract lengths, region centres, electrode coordinates, gain matrix and averaged template files (`.npy`, `.npz`, `.tsv`, `.txt`).

> **Note on data use:** raw sEEG recordings are not included. Please make sure you have the right to use any patient-derived data before reusing or redistributing it. The data license may differ from the code license.

## Getting started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

### Scripts

| Method | Script in `src/` |
|--------|------------------|
| 1. Adam + BPTT | `Cheif_ICs_GraDes_epi_avg_rk4.py` |
| 2. L-BFGS + BPTT | `Cheif_ICs_LbFs_epi_avg_rk4.py` |
| 3. CNN parameter regression | `Cheif_ICs_PINNs_epi_avg_rk4.py` |
| 4. PINN (SIREN) | `Cheif_Ics_truePINNs_avg.py` |
| 5. GNN prior + Neural ODE | `Cheif_ICs_GNNxPINN_epi_avg.py` |
| 6. Gradient-free (CMA-ES / DE) | `Cheif_ICs_NetDyn_epi_avg_rk4.py` |

### Inputs

Each script reads two files, with paths set near the top of the script (edit them to match your folders):

- `weights_avg.npy`: the 29 × 29 connectivity matrix (in `data/atlas/`)
- `avg_clean_seeg.edf`: the preprocessed 29-region SEEG recording (not included, see the data note above)

### Running

Each script takes a **process ID** as its only argument. Experiments are split across processes, so you launch one process per CPU core (IDs `0` to `n_cores - 1`):

```bash
python src/Cheif_ICs_GraDes_epi_avg_rk4.py 0
python src/Cheif_ICs_GraDes_epi_avg_rk4.py 1
# ... one per core
```

Each process writes `optimization_results_process_<id>.txt` (a tab-separated table of loss, global coupling, Iext1, Iext2, tau0, tau2 and the 29 regional x0 values). Methods 5 and 6 also write `uncertainty_process_<id>.csv`. The PINN script (Method 4) also accepts `--check` to run a derivative self-check without training.

To also reproduce the statistics and plots from the report, install the extra packages:

```bash
pip install -r requirements-analysis.txt
```

Main tools: Python, PyTorch, MNE-Python, The Virtual Brain (TVB), MATLAB 2024, and 3D Slicer (any recent version; the project used the latest release available in February 2026).

## Limitations and future work

- Only one patient and one resting-state recording were analyzed.
- The CNN is trained on a single recording, so no real amortization benefit is realized; the GNN + Neural ODE method was untested beyond code review at the time of writing.
- Model predictions were not compared against real surgical outcomes.
- Future work: loss functions that weight slow rhythms equally, hybrid fast-then-refine optimization, multi-patient validation, and comparison with surgical outcomes.

## Full report

The complete methodology, results and statistical analysis are in [`docs/report.pdf`](docs/report.pdf).

## Citation

```
Singh, A. (2026). Patient-Specific Parameter Estimation in the Epileptor Model:
A Comparative Optimization Study. Internship report, Cognitive Brain Dynamics Lab,
National Brain Research Centre. Supervisor: Prof. Arpan Banerjee.
```

## License

The source code is released under the [MIT License](LICENSE). The report and figures are all rights reserved, and the patient-derived data is not licensed for reuse. See [NOTICE.md](NOTICE.md) for details.

## Acknowledgements

Prof. Arpan Banerjee and the Cognitive Brain Dynamics Lab, National Brain Research Centre.
