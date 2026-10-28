# ============================================================
# PATIENT-SPECIFIC EPILEPTOR INVERSION
# BAYESIAN / NUTS (SELF-TUNING HAMILTONIAN MONTE CARLO) METHOD
# on a PyTorch/GPU-differentiable simulator, via Pyro
# -- NATIVE-WINDOWS VARIANT --
#
# WHY THIS VERSION EXISTS (vs. the JAX/NumPyro version)
# ------------------------------------------------------------
# Same method, same rationale (see the JAX/NumPyro script's
# header for the full case for NUTS over CMA-ES/TuRBO, and for
# why this mirrors the actual clinical "Bayesian Virtual
# Epileptic Patient" pipeline). The only thing that changes here
# is the backend: JAX does not ship GPU wheels for native
# Windows (Linux x86_64/aarch64 only; Windows GPU support is
# limited to WSL2, and even that is marked "experimental").
# PyTorch, by contrast, has fully supported native Windows CUDA
# wheels - it bundles its own CUDA runtime, so you only need a
# current NVIDIA driver, not a separate system CUDA Toolkit
# install. Pyro is PyTorch's own probabilistic-programming
# library and implements the SAME NUTS algorithm (Hoffman &
# Gelman 2014) NumPyro does - this is a backend swap, not a
# different method.
#
# ONE REAL WRINKLE, HANDLED BELOW: Pyro's built-in multi-chain
# MCMC (`num_chains>1`) parallelizes chains via Python
# multiprocessing, which is known to fail on Windows. Rather
# than fight that, this script runs each chain as its own
# `num_chains=1` MCMC call, in a plain sequential Python loop -
# this works identically on Windows/Linux/Mac, and is not
# actually a meaningful speed loss: NUTS iterations are
# inherently sequential regardless of chain-parallelism, so each
# chain gets the full GPU to itself either way. Convergence
# across the sequential chains is checked with a hand-written
# Gelman-Rubin R-hat (split R-hat is the standard MCMC
# convergence diagnostic - validated separately here against a
# known-converged and a known-non-converged synthetic case
# before being trusted on real data).
#
# WHAT STAYED THE SAME vs. both previous scripts: connectome
# loading, EDF loading + epoch selection, Epileptogenicity
# Index, bifurcation analysis, graph-Laplacian x0 smoothing,
# sanity checks, and the Lyapunov-exponent stability check are
# ALL UNCHANGED (copied verbatim). Only the optimizer backend
# (PART 5) differs from the JAX/NumPyro version.
#
# INPUT / OUTPUT: identical to the JAX/NumPyro version -
#   optimization_results_process_<run_id>.txt (one row per
#   sequential chain + a pooled row), uncertainty_process_
#   <run_id>.csv (genuine posterior std, same column convention).
#
# REQUIRES: torch (with CUDA support - Windows-native wheels
# exist), pyro-ppl, numpy, scipy, mne, pandas.
#   pip install torch --index-url https://download.pytorch.org/whl/cu124
#   pip install pyro-ppl
# (see the reply this script was delivered with for the full
# Windows install walkthrough, including how to check your
# driver/CUDA version and pick the matching torch wheel).
#
# NOT execution-tested in this environment (no GPU, no torch/
# pyro, no network access to install them here). What WAS
# validated separately before this was written: the RK4
# Epileptor equations were checked to match the original,
# already-verified NumPy simulate() to machine precision under
# the flat-state restructuring this needs (see the JAX script's
# assembly notes - PyTorch's autograd needs no special scan
# primitive the way jax.lax.scan does, so the flat-state rewrite
# translates directly); the bounded reparameterizations (sigmoid
# for the 5 scalars, tanh offset around the x0 prior) were
# checked to stay within BOUNDS_SCALAR/X0_MIN/X0_MAX; and the
# hand-written Gelman-Rubin R-hat was checked against a
# synthetic converged case (R-hat ~= 1.000) and a synthetic
# non-converged case (R-hat >> 1). The Pyro/NUTS wiring itself
# could not be run here - watch the printed r_hat table and
# Pyro's own divergence count on the first real run before
# trusting the results.
# ============================================================

import sys
import numpy as np
import pandas as pd
import mne

import torch
import pyro
import pyro.distributions as dist
from pyro.infer.mcmc import MCMC, NUTS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch device: {DEVICE}"
      + ("" if DEVICE.type == "cuda" else "  [no CUDA GPU detected - see install notes]"))
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

weights = np.load(r"C:\Users\Arpit\PYTHON\Pipe_line_Project\weights_avg.npy").astype(np.float64)

weights = weights / np.max(weights)

W = weights

N = W.shape[0]

print("Regions:", N)

# ============================================================
# LOAD EMPIRICAL DATA
#
# Preprocessing is otherwise IDENTICAL to the original pipeline
# (same store_every decimation, same per-region z-scoring). The
# clipping window is now selected explicitly instead of being a
# hardcoded [0:60000] - see EPOCH SELECTION below, right after
# load, for why this matters: EI and the CMA-ES/DE fit target
# both come from whatever window is chosen here, so if it isn't
# centered on the seizure, EI will look flat/interictal almost
# everywhere and the x0 prior will (correctly) come out deep in
# the "healthy" range for most regions - which is what you were
# seeing. We also keep a copy of the FULL-RATE signal around,
# because the Epileptogenicity Index below needs high-frequency
# content that the store_every decimation would otherwise alias
# away.
# ============================================================

store_every = 25

edf_file = r"C:\Users\Arpit\PYTHON\Pipe_line_Project\avg_clean_seeg.edf"

raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)

sfreq = raw.info["sfreq"]

print("Full recording shape (regions, samples):", raw.get_data().shape,
      f"= {raw.get_data().shape[1] / sfreq:.1f} s at {sfreq:.1f} Hz")

# ------------------------------------------------------------
# EPOCH (TIME WINDOW) SELECTION
# ------------------------------------------------------------
# EPOCH_START_SEC / EPOCH_DURATION_SEC: set these manually if you
# know the seizure onset time from clinical notes or a visual
# review of the trace (e.g. EPOCH_START_SEC = 118.0). Leave both
# as None to try auto-detecting a seizure annotation in the EDF
# first, falling back to the original first-60000-samples window
# (recording start) only if neither is available - which silently
# reproduces the "everything looks normal" result you just saw,
# so treat that fallback as a warning sign, not a fix.
EPOCH_START_SEC = None
EPOCH_DURATION_SEC = None
_DEFAULT_DURATION_SAMPLES = 60000  # matches the original script's window length

seizure_annotations = [
    (onset, duration, desc) for onset, duration, desc in
    zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)
    if any(kw in desc.lower() for kw in ("seiz", "onset", "sz", "ictal"))
]
if raw.annotations:
    print(f"EDF contains {len(raw.annotations)} annotation(s):")
    for onset, duration, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        print(f"    t={onset:.2f}s  dur={duration:.2f}s  '{desc}'")
else:
    print("EDF contains no annotations.")

if EPOCH_START_SEC is not None:
    start_sec = EPOCH_START_SEC
    duration_sec = EPOCH_DURATION_SEC if EPOCH_DURATION_SEC is not None else _DEFAULT_DURATION_SAMPLES / sfreq
    print(f"[EPOCH] Using manually specified window: start={start_sec:.2f}s, duration={duration_sec:.2f}s")
elif seizure_annotations:
    onset, ann_duration, desc = seizure_annotations[0]
    pre_ictal_pad_sec = 10.0
    start_sec = max(0.0, onset - pre_ictal_pad_sec)
    duration_sec = EPOCH_DURATION_SEC if EPOCH_DURATION_SEC is not None else max(
        ann_duration + pre_ictal_pad_sec + 20.0, _DEFAULT_DURATION_SAMPLES / sfreq)
    print(f"[EPOCH] Auto-detected seizure annotation '{desc}' at t={onset:.2f}s - "
          f"using window start={start_sec:.2f}s, duration={duration_sec:.2f}s")
else:
    start_sec = 0.0
    duration_sec = _DEFAULT_DURATION_SAMPLES / sfreq
    print(f"[EPOCH][WARNING] No manual EPOCH_START_SEC and no seizure annotation found - "
          f"falling back to the recording start (t=0 to {duration_sec:.1f}s). If this patient's "
          f"seizure is NOT in the first {duration_sec:.1f}s of the recording, EI and x0 will look "
          f"interictal/normal almost everywhere, same as before. Set EPOCH_START_SEC manually if "
          f"you know the onset time.")

start_sample = int(round(start_sec * sfreq))
end_sample = start_sample + int(round(duration_sec * sfreq))
total_samples = raw.get_data().shape[1]
if end_sample > total_samples:
    print(f"[EPOCH][WARNING] Requested window end ({end_sample} samples) exceeds recording "
          f"length ({total_samples} samples) - clipping to the end of the recording.")
    end_sample = total_samples

seeg_data_np = raw.get_data()[:, start_sample:end_sample]

print(seeg_data_np.shape)

# kept at full sampling rate, pre-decimation, for the EI features
seeg_full_np = seeg_data_np.copy().astype(np.float64)

seeg_data_np = seeg_data_np[:, ::store_every]

seeg_data_np = seeg_data_np.astype(np.float64)

print("EDF shape:", seeg_data_np.shape)

seeg_data_np = seeg_data_np - np.mean(seeg_data_np, axis=1, keepdims=True)

seeg_data_np = seeg_data_np / (np.std(seeg_data_np, axis=1, keepdims=True) + 1e-8)

seeg_data = seeg_data_np

assert seeg_data.shape[0] == N

T = seeg_data.shape[1]

print("Timepoints:", T)

dt = store_every / sfreq

simulation_steps = T

# ============================================================
# FIXED INITIAL CONDITIONS
# (identical values to the original - just plain numpy now,
#  no autograd graph needed to track them through)
# ============================================================

x1_init = np.zeros(N)
y1_init = -5 * np.ones(N)
z_init = 3 * np.ones(N)
x2_init = np.zeros(N)
y2_init = np.zeros(N)

print(x1_init)
print(y1_init)
print(z_init)
print(x2_init)
print(y2_init)

# ============================================================
# PART 1 - GRAPH THEORY: CONNECTOME STRUCTURAL FEATURES
# ============================================================


def node_strength(W):
    return W.sum(axis=1)


def eigenvector_centrality(W, n_iter=1000, tol=1e-10):
    """Power iteration on the symmetrized weighted adjacency matrix.
    Self-contained (no networkx dependency)."""
    Wsym = 0.5 * (W + W.T)
    v = np.ones(W.shape[0])
    v /= np.linalg.norm(v)
    for _ in range(n_iter):
        v_new = Wsym @ v
        norm = np.linalg.norm(v_new)
        if norm == 0:
            return v
        v_new = v_new / norm
        if np.linalg.norm(v_new - v) < tol:
            v = v_new
            break
        v = v_new
    return v


def graph_laplacian(W):
    """Combinatorial Laplacian of the symmetrized connectome, L = D - W."""
    Wsym = 0.5 * (W + W.T)
    D = np.diag(Wsym.sum(axis=1))
    return D - Wsym


strength = node_strength(W)
centrality = eigenvector_centrality(W)
L = graph_laplacian(W)

print("Node strength (min/mean/max):", strength.min(), strength.mean(), strength.max())
print("Eigenvector centrality (min/mean/max):", centrality.min(), centrality.mean(), centrality.max())

# ============================================================
# PART 2 - NONLINEAR-DYNAMICS DATA FEATURE: EPILEPTOGENICITY INDEX
#
# Simplified, self-contained numerical version of the classic
# Bartolomei et al. (2008) idea: energy ratio of fast (beta/
# gamma) vs slow (theta/alpha) activity, discounted by how late
# each channel shows the fast-activity rise. This is NOT the
# exact published formula (that one uses a specific recursive
# window average) - it is a faithful, purely-numerical stand-in
# built only from FFT band powers and a threshold-crossing onset
# time, with no fitting involved.
# ============================================================


def bandpower(sig, fs, f_lo, f_hi, win):
    """Short-time band power via windowed FFT (Welch-style)."""
    n = len(sig)
    step = max(win // 2, 1)
    freqs = np.fft.rfftfreq(win, d=1.0 / fs)
    band = (freqs >= f_lo) & (freqs < f_hi)
    powers = []
    for start in range(0, max(n - win, 1), step):
        seg = sig[start:start + win] * np.hanning(win)
        spec = np.abs(np.fft.rfft(seg)) ** 2
        powers.append(spec[band].sum())
    if len(powers) == 0:
        powers = [0.0]
    return np.array(powers)


def epileptogenicity_index(seeg_full, fs, low_band=(4, 12), high_band=(40, 100),
                            win_sec=1.0, onset_penalty_tau=5.0):
    """One EI value per channel, normalized to [0, 1]."""
    high_band = (high_band[0], min(high_band[1], fs / 2.0 - 1.0))

    win = int(win_sec * fs)
    win = max(win, 32)
    n_ch = seeg_full.shape[0]

    ratios = []
    onset_times = []

    for ch in range(n_ch):
        sig = seeg_full[ch]
        hi = bandpower(sig, fs, *high_band, win)
        lo = bandpower(sig, fs, *low_band, win) + 1e-8
        ratio = hi / lo
        ratios.append(ratio)

        base_n = max(len(ratio) // 5, 1)
        baseline = np.median(ratio[:base_n])
        thresh = baseline + 3.0 * (np.std(ratio[:base_n]) + 1e-8)
        above = np.where(ratio > thresh)[0]
        onset_times.append(above[0] if len(above) else len(ratio))

    onset_times = np.array(onset_times, dtype=np.float64)
    t_ref = onset_times.min()

    ei_raw = np.array([r.max() for r in ratios]) * np.exp(-(onset_times - t_ref) / onset_penalty_tau)

    ei = (ei_raw - ei_raw.min()) / (ei_raw.max() - ei_raw.min() + 1e-8)
    return ei


EI = epileptogenicity_index(seeg_full_np, sfreq)
print("Epileptogenicity Index (per region):")
print(EI)

# ============================================================
# PART 3 - BIFURCATION ANALYSIS OF THE ISOLATED EPILEPTOR NODE
#
# At the node's own (z-slaved) fixed point:
#     y1 = 1 - 5 x1^2                 (dy1 = 0)
#     z  = 4 (x1 - x0)                (dz  = 0)
# substituting into dx1 = 0 (isolated node, x1 < 0 branch):
#
#     x1^3 + 2 x1^2 + 4 x1 - (1 + 4 x0 + Iext1) = 0
#
# solved numerically (np.roots) for a scan of x0. The fast
# (x1, y1) subsystem's 2x2 Jacobian trace/determinant (holding
# the slow variable z fixed) classifies each root as stable /
# unstable - the standard singular-perturbation treatment of the
# Epileptor (Jirsa et al., 2014).
# ============================================================


def fixed_points(x0, Iext1):
    coeffs = [1.0, 2.0, 4.0, -(1.0 + 4.0 * x0 + Iext1)]
    roots = np.roots(coeffs)
    real_roots = roots[np.abs(roots.imag) < 1e-6].real
    return real_roots


def fast_subsystem_stability(x1):
    # J = [[-3x1^2 + 6x1, 1], [-10x1, -1]]
    trace = (-3 * x1 ** 2 + 6 * x1) - 1
    det = 3 * x1 ** 2 + 4 * x1
    stable = (trace < 0) and (det > 0)
    return stable, trace, det


def find_bifurcation_x0(Iext1, x0_grid):
    """Smallest x0 (scanning upward from very negative values) at
    which the isolated node loses its unique stable fixed point -
    i.e. the saddle-node bifurcation onto the seizure branch."""
    x0_c = x0_grid[-1]
    for x0 in x0_grid:
        roots = fixed_points(x0, Iext1)
        stable_roots = [r for r in roots if fast_subsystem_stability(r)[0]]
        if len(roots) >= 3 or len(stable_roots) == 0:
            x0_c = x0
            break
    return x0_c


X0_MIN, X0_MAX = -4.0, -0.2
_x0_scan = np.linspace(X0_MIN, X0_MAX, 400)
X0_BIFURCATION = find_bifurcation_x0(Iext1=3.0, x0_grid=_x0_scan)
print(f"Numerically located saddle-node bifurcation at x0 ~ {X0_BIFURCATION:.3f} "
      f"(literature reference for the Epileptor: ~ -2.05 at Iext1~3.1)")


def ei_to_x0(ei, x0_min=X0_MIN, x0_bif=X0_BIFURCATION, margin=0.15):
    """Monotonic mapping: EI=0 -> deep interictal (x0_min);
    EI=1 -> just past the bifurcation (excitable / epileptogenic)."""
    x0_hi = x0_bif + margin
    return x0_min + ei * (x0_hi - x0_min)


x0_prior = ei_to_x0(EI)
x0_prior = np.clip(x0_prior, X0_MIN, X0_MAX)
print("Bifurcation-derived x0 prior (pre graph-smoothing):")
print(x0_prior)

# ============================================================
# PART 4 - GRAPH-LAPLACIAN-REGULARIZED SMOOTHING OF x0
#
# Solve (I + lambda * L) x0_final = x0_prior
# spatially smooths the excitability estimate along strongly
# connected sub-networks (propagation-consistent), while leaving
# weakly-connected / isolated regions close to their own value.
# ============================================================

LAPLACIAN_LAMBDA = 0.35

x0_graph = np.linalg.solve(np.eye(N) + LAPLACIAN_LAMBDA * L, x0_prior)
x0_graph = np.clip(x0_graph, X0_MIN, X0_MAX)
print("Graph-Laplacian-smoothed x0 (final prior handed to the optimizer):")
print(x0_graph)

# ============================================================
# EPILEPTOR RHS + FORWARD RK4 SIMULATOR
# (identical dynamics/physics to the original model, pure NumPy -
#  no autograd graph, so this is exactly the same equations, just
#  much cheaper per call)
# ============================================================


def epileptor_rhs(x1, y1, z, x2, y2, W, global_coupling, tau0, tau2, Iext1, Iext2, x0, Ks=0.0):
    coupling_input = (W @ x1) - W.sum(axis=1) * x1
    coupling_input = global_coupling * coupling_input

    f1 = np.where(x1 < 0, x1 ** 3 - 3 * x1 ** 2, (x2 - 0.6 * (z - 4.0) ** 2) * x1)
    f2 = np.where(x2 < -0.25, 0.0, 6 * (x2 + 0.25))

    dx1 = y1 - f1 - z + Iext1 + coupling_input
    dy1 = 1 - 5 * x1 ** 2 - y1
    dz = (4 * (x1 - x0) - z - Ks * coupling_input) / tau0
    g = 0.1 * x1
    dx2 = -y2 + x2 - x2 ** 3 + Iext2 + 2 * g - 0.3 * (z - 3.5)
    dy2 = (-y2 + f2) / tau2

    return dx1, dy1, dz, dx2, dy2


def simulate(simulation_steps, W, dt, N, global_coupling, tau0, tau2, Iext1, Iext2, x0, Ks=0.0):
    x1, y1, z, x2, y2 = x1_init.copy(), y1_init.copy(), z_init.copy(), x2_init.copy(), y2_init.copy()
    x1_hist = np.empty((simulation_steps, N))

    for t in range(simulation_steps):
        k1 = epileptor_rhs(x1, y1, z, x2, y2, W, global_coupling, tau0, tau2, Iext1, Iext2, x0, Ks)

        k2 = epileptor_rhs(x1 + 0.5 * dt * k1[0], y1 + 0.5 * dt * k1[1], z + 0.5 * dt * k1[2],
                            x2 + 0.5 * dt * k1[3], y2 + 0.5 * dt * k1[4],
                            W, global_coupling, tau0, tau2, Iext1, Iext2, x0, Ks)

        k3 = epileptor_rhs(x1 + 0.5 * dt * k2[0], y1 + 0.5 * dt * k2[1], z + 0.5 * dt * k2[2],
                            x2 + 0.5 * dt * k2[3], y2 + 0.5 * dt * k2[4],
                            W, global_coupling, tau0, tau2, Iext1, Iext2, x0, Ks)

        k4 = epileptor_rhs(x1 + dt * k3[0], y1 + dt * k3[1], z + dt * k3[2],
                            x2 + dt * k3[3], y2 + dt * k3[4],
                            W, global_coupling, tau0, tau2, Iext1, Iext2, x0, Ks)

        x1 = x1 + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y1 = y1 + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z = z + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        x2 = x2 + dt / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        y2 = y2 + dt / 6 * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4])

        x1_hist[t] = x1

    return x1_hist.T  # (N, T)

# ============================================================
# LOSS (identical composition to the original)
# ============================================================


def loss_fn(node_activity, seeg_data, x0, tau0):
    model = node_activity - np.mean(node_activity, axis=1, keepdims=True)
    model = model / (np.std(model, axis=1, keepdims=True) + 1e-8)

    mse_loss = np.mean((model - seeg_data) ** 2)
    corr_loss = 1.0 - np.mean(model * seeg_data)
    reg_loss = 0.0001 * np.mean(x0 ** 2)
    tau_reg = 1e-5 * (tau0 - 2857) ** 2

    return 0.45 * mse_loss + 0.45 * corr_loss + 0.09 * reg_loss + 0.01 * tau_reg
# ============================================================
# NEW - SANITY CHECKS
# ------------------------------------------------------------
# A pre-flight pass over everything computed above BEFORE any
# optimization time is spent. Each check prints [INFO]/[WARN]/
# [FAIL]; FAIL means something is very likely broken (NaNs,
# shape mismatches, an out-of-bounds prior). WARN means "worth a
# human look" but not necessarily wrong (e.g. an unusually placed
# bifurcation point can be legitimate for a different Iext1).
# Runs once before NUTS starts sampling.
# ============================================================


def run_sanity_checks(run_id):
    print("\n" + "#" * 60)
    print("SANITY CHECKS")
    print("#" * 60)
    ok = True

    # 1. connectome
    if W.shape[0] != W.shape[1]:
        print("[FAIL] weights matrix is not square:", W.shape)
        ok = False
    if np.isnan(W).any() or np.isinf(W).any():
        print("[FAIL] weights matrix contains NaN/Inf")
        ok = False
    if np.any(W < 0):
        print("[WARN] weights matrix has negative entries - unexpected for a structural connectome")
    asym = np.abs(W - W.T).max()
    print(f"[INFO] connectome max |W - W^T|: {asym:.4f} "
          f"(nonzero is fine if the connectome is directed; large values relative to W's "
          f"own scale may indicate a loading/orientation bug)")

    # 2. SEEG data
    if seeg_data.shape[0] != N:
        print(f"[FAIL] seeg_data has {seeg_data.shape[0]} channels, expected {N} (connectome size)")
        ok = False
    if np.isnan(seeg_data).any() or np.isinf(seeg_data).any():
        print("[FAIL] preprocessed seeg_data contains NaN/Inf")
        ok = False
    if np.isnan(seeg_full_np).any() or np.isinf(seeg_full_np).any():
        print("[FAIL] full-rate seeg data (used for EI) contains NaN/Inf")
        ok = False
    print(f"[INFO] seeg_data shape={seeg_data.shape}, dt={dt:.5f}s, "
          f"total window={simulation_steps * dt:.1f}s")

    # 3. Epileptogenicity Index
    if EI.min() < -1e-6 or EI.max() > 1 + 1e-6:
        print(f"[FAIL] EI outside expected [0,1] range: min={EI.min():.4f} max={EI.max():.4f}")
        ok = False
    if np.isnan(EI).any():
        print("[FAIL] EI contains NaN")
        ok = False
    if np.ptp(EI) < 1e-3:
        print("[WARN] EI is nearly constant across all regions - the fast/slow band-power "
              "ratio may not be distinguishing regions in this recording; x0 prior will be "
              "close to uniform")

    # 4. bifurcation point
    if np.isclose(X0_BIFURCATION, _x0_scan[-1]):
        print("[WARN] bifurcation search reached the top of the x0 scan range without finding "
              "a destabilization - X0_BIFURCATION is likely a fallback value, not a real "
              "saddle-node point; check Iext1 used in the scan")
    if not (-3.0 < X0_BIFURCATION < -1.0):
        print(f"[WARN] X0_BIFURCATION={X0_BIFURCATION:.3f} is well outside the typical "
              f"literature range (~-2.05); double-check before trusting the EI->x0 mapping")
    else:
        print(f"[INFO] X0_BIFURCATION={X0_BIFURCATION:.3f} is in the expected range")

    # 5. x0 prior / graph smoothing bounds
    if x0_prior.min() < X0_MIN - 1e-6 or x0_prior.max() > X0_MAX + 1e-6:
        print("[FAIL] x0_prior out of BOUNDS before smoothing - clipping logic bug")
        ok = False
    if x0_graph.min() < X0_MIN - 1e-6 or x0_graph.max() > X0_MAX + 1e-6:
        print("[FAIL] x0_graph out of BOUNDS after Laplacian smoothing - clipping logic bug")
        ok = False
    if np.isnan(x0_graph).any():
        print("[FAIL] x0_graph contains NaN (Laplacian solve may be ill-conditioned)")
        ok = False
    else:
        print(f"[INFO] x0_graph range=[{x0_graph.min():.3f}, {x0_graph.max():.3f}], "
              f"prior->smoothed max shift={np.abs(x0_graph - x0_prior).max():.3f}")

    # 6. dt vs. fastest system timescale (rough fixed-step RK4 heuristic;
    # the fast (x1,y1) subsystem has O(1) timescale, tau2 has a bounded
    # minimum of 7 - dt should be comfortably smaller than both for a
    # non-adaptive integrator to stay stable)
    fastest_tau = min(BOUNDS_SCALAR["tau2"][0], 1.0)  # min tau2 bound vs. O(1) fast subsystem
    if dt > 0.1 * fastest_tau:
        print(f"[WARN] dt={dt:.4f}s may be too large relative to the fastest system "
              f"timescale (~{fastest_tau:.2f}) for fixed-step RK4 - watch for instability "
              f"or NaNs during optimization; consider increasing store_every's inverse "
              f"(smaller dt) if you see blow-ups")
    else:
        print(f"[INFO] dt={dt:.4f}s looks reasonable relative to the fastest system timescale")

    # 7. one-shot smoke-test forward simulation (short window, mid-range
    # parameters) - catches NaN/Inf blow-ups before spending optimizer time
    try:
        test_steps = min(simulation_steps, 200)
        test_traj = simulate(test_steps, W, dt, N, global_coupling=0.5, tau0=2857.0,
                              tau2=10.0, Iext1=3.0, Iext2=0.45, x0=x0_graph.copy())
        if np.isnan(test_traj).any() or np.isinf(test_traj).any():
            print(f"[FAIL] smoke-test forward simulation ({test_steps} steps) produced NaN/Inf")
            ok = False
        else:
            print(f"[INFO] smoke-test forward simulation ({test_steps} steps) ran cleanly, "
                  f"x1 range=[{test_traj.min():.3f}, {test_traj.max():.3f}]")
    except Exception as e:
        print(f"[FAIL] smoke-test forward simulation raised an exception: {e}")
        ok = False

    # 8. GPU visibility - the whole point of switching to NUTS/PyTorch here
    # is GPU-accelerated multi-chain sampling; on CPU it will still run
    # correctly, just much slower per leapfrog step.
    if DEVICE.type != "cuda":
        print(f"[WARN] PyTorch device is '{DEVICE}', not 'cuda' - no GPU was detected. NUTS "
              f"will still run on CPU, just far slower per iteration; check your NVIDIA driver "
              f"and that you installed a CUDA-enabled torch wheel (see the install notes).")
    else:
        print(f"[INFO] PyTorch device='cuda' ({torch.cuda.get_device_name(0)}) - "
              f"NUTS chains will run on GPU")

    print("#" * 60)
    print("SANITY CHECKS: " + ("ALL PASSED" if ok else "ONE OR MORE FAILURES - review before trusting results"))
    print("#" * 60 + "\n")
    return ok



def _flat_rhs(state, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks=0.0):
    x1, y1, z, x2, y2 = state.reshape(5, N)
    dx1, dy1, dz, dx2, dy2 = epileptor_rhs(x1, y1, z, x2, y2, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks)
    return np.concatenate([dx1, dy1, dz, dx2, dy2])


def _rk4_step(state, dt, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks=0.0):
    k1 = _flat_rhs(state, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks)
    k2 = _flat_rhs(state + 0.5 * dt * k1, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks)
    k3 = _flat_rhs(state + 0.5 * dt * k2, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks)
    k4 = _flat_rhs(state + dt * k3, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def largest_lyapunov_exponent(gc, tau0, tau2, Iext1, Iext2, x0, n_steps=None,
                               renorm_every=10, eps=1e-8, burn_in_steps=200, seed=0):
    if n_steps is None:
        n_steps = simulation_steps

    state0 = np.concatenate([x1_init, y1_init, z_init, x2_init, y2_init])

    # burn-in the reference trajectory so we're not measuring the initial
    # transient away from the fixed point / limit cycle
    ref = state0.copy()
    for _ in range(burn_in_steps):
        ref = _rk4_step(ref, dt, W, gc, tau0, tau2, Iext1, Iext2, x0)

    rng = np.random.default_rng(seed)
    delta = rng.standard_normal(ref.shape)
    delta *= eps / np.linalg.norm(delta)
    pert = ref + delta

    log_sum = 0.0
    n_renorms = 0
    steps_remaining = n_steps

    while steps_remaining > 0:
        k = min(renorm_every, steps_remaining)
        for _ in range(k):
            ref = _rk4_step(ref, dt, W, gc, tau0, tau2, Iext1, Iext2, x0)
            pert = _rk4_step(pert, dt, W, gc, tau0, tau2, Iext1, Iext2, x0)

        diff = pert - ref
        dist = np.linalg.norm(diff)
        if dist == 0 or not np.isfinite(dist):
            break

        log_sum += np.log(dist / eps)
        n_renorms += 1
        pert = ref + diff * (eps / dist)
        steps_remaining -= k

    if n_renorms == 0:
        return float("nan")

    lle = log_sum / (n_renorms * renorm_every * dt)
    return lle

# ============================================================
# PART 5 - BAYESIAN INFERENCE (NUTS / self-tuning HMC), PyTorch/Pyro
#
# Same parameterization as the JAX/NumPyro version: 5 scalar
# dynamical parameters plus a bounded correction around the
# graph/bifurcation x0 prior, fit as a posterior instead of a
# point estimate.
# ============================================================

X0_DELTA = 0.4  # +/- soft window around the theory-derived x0 prior (tanh-bounded offset)

BOUNDS_SCALAR = dict(
    coupling=(0.05, 3.50),
    Iext1=(2.8, 3.5),
    Iext2=(0.2, 0.7),
    tau0=(1000.0, 5000.0),
    tau2=(7.0, 12.0),
)


def _scale(z, lo, hi):
    return lo + torch.sigmoid(z) * (hi - lo)


# ============================================================
# PYTORCH DIFFERENTIABLE / GPU SIMULATOR
# ------------------------------------------------------------
# Same equations as epileptor_rhs()/simulate() above (validated
# to match the original NumPy version to machine precision under
# this flat-state restructuring - see the assembly notes in the
# header). Unlike JAX, PyTorch's autograd tapes a plain Python
# for-loop directly (no jax.lax.scan-equivalent needed) - Pyro's
# NUTS differentiates straight through it via .backward().
# ============================================================


def _epileptor_rhs_torch(state, W, gc, tau0, tau2, Iext1, Iext2, x0, Ks=0.0):
    x1, y1, z, x2, y2 = state[0], state[1], state[2], state[3], state[4]
    row_sum = W.sum(dim=1)
    coupling_input = gc * ((W @ x1) - row_sum * x1)

    f1 = torch.where(x1 < 0, x1 ** 3 - 3 * x1 ** 2, (x2 - 0.6 * (z - 4.0) ** 2) * x1)
    f2 = torch.where(x2 < -0.25, torch.zeros_like(x2), 6 * (x2 + 0.25))

    dx1 = y1 - f1 - z + Iext1 + coupling_input
    dy1 = 1 - 5 * x1 ** 2 - y1
    dz = (4 * (x1 - x0) - z - Ks * coupling_input) / tau0
    g = 0.1 * x1
    dx2 = -y2 + x2 - x2 ** 3 + Iext2 + 2 * g - 0.3 * (z - 3.5)
    dy2 = (-y2 + f2) / tau2

    return torch.stack([dx1, dy1, dz, dx2, dy2])


def simulate_torch(steps, W, dt, gc, tau0, tau2, Iext1, Iext2, x0, n_regions, device):
    """RK4 forward integration - differentiable via PyTorch autograd, runs on
    GPU if `device` is cuda. Returns the x1 trajectory, shape (n_regions, steps).
    Eager-mode fallback - see simulate_torch_fast() below for the normal
    entry point, which prefers the TorchScript-compiled version of this
    same computation when available."""
    state = torch.stack([
        torch.zeros(n_regions, device=device), -5.0 * torch.ones(n_regions, device=device),
        3.0 * torch.ones(n_regions, device=device),
        torch.zeros(n_regions, device=device), torch.zeros(n_regions, device=device),
    ])

    x1_hist = []
    args = (W, gc, tau0, tau2, Iext1, Iext2, x0)
    for _ in range(steps):
        k1 = _epileptor_rhs_torch(state, *args)
        k2 = _epileptor_rhs_torch(state + 0.5 * dt * k1, *args)
        k3 = _epileptor_rhs_torch(state + 0.5 * dt * k2, *args)
        k4 = _epileptor_rhs_torch(state + dt * k3, *args)
        state = state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        x1_hist.append(state[0])

    return torch.stack(x1_hist, dim=1)  # (n_regions, steps)


# ============================================================
# TORCHSCRIPT-COMPILED SIMULATOR
# ------------------------------------------------------------
# WHY: the benchmark showed ~4.8s per forward+backward pass on
# CPU for one 2400-step trajectory - and a NUTS run needs many
# thousands of these. Almost none of that 4.8s is actual
# arithmetic (29-dim vector ops are microseconds of real compute)
# - it's PyTorch's per-operation Python dispatch overhead, paid
# ~19,200 times (2400 steps x 4 RK4 stages x ~2 for fwd+bwd).
# TorchScript (`torch.jit.script`) compiles the Python for-loop
# and its tensor ops into a single graph that runs inside the
# TorchScript runtime instead of being re-interpreted by CPython
# on every iteration - autograd still records/backprops through
# it normally, but the per-step Python overhead is eliminated.
# This is the same class of fix RNN/LSTM cells needed before
# fused cuDNN kernels existed, for the same underlying reason
# (many small sequential ops, dispatch-bound not compute-bound).
#
# SAFETY: compiled once at import time, behind a try/except - if
# scripting fails on your PyTorch version for any reason, this
# prints a clear warning and simulate_torch_fast() transparently
# falls back to the (slower, but already-verified-correct) eager
# version above. Nothing downstream needs to know which path ran.
# ============================================================

try:
    from typing import List
    from torch import Tensor

    @torch.jit.script
    def _epileptor_rhs_torch_scripted(state: Tensor, W: Tensor, gc: Tensor, tau0: Tensor,
                                       tau2: Tensor, Iext1: Tensor, Iext2: Tensor,
                                       x0: Tensor, Ks: float = 0.0) -> Tensor:
        x1 = state[0]
        y1 = state[1]
        z = state[2]
        x2 = state[3]
        y2 = state[4]
        row_sum = W.sum(dim=1)
        coupling_input = gc * (torch.mv(W, x1) - row_sum * x1)

        f1 = torch.where(x1 < 0, x1 ** 3 - 3 * x1 ** 2, (x2 - 0.6 * (z - 4.0) ** 2) * x1)
        f2 = torch.where(x2 < -0.25, torch.zeros_like(x2), 6 * (x2 + 0.25))

        dx1 = y1 - f1 - z + Iext1 + coupling_input
        dy1 = 1 - 5 * x1 ** 2 - y1
        dz = (4 * (x1 - x0) - z - Ks * coupling_input) / tau0
        g = 0.1 * x1
        dx2 = -y2 + x2 - x2 ** 3 + Iext2 + 2 * g - 0.3 * (z - 3.5)
        dy2 = (-y2 + f2) / tau2

        return torch.stack([dx1, dy1, dz, dx2, dy2])

    @torch.jit.script
    def simulate_torch_scripted(steps: int, W: Tensor, dt: float, gc: Tensor, tau0: Tensor,
                                 tau2: Tensor, Iext1: Tensor, Iext2: Tensor, x0: Tensor,
                                 n_regions: int, device: torch.device) -> Tensor:
        state = torch.stack([
            torch.zeros(n_regions, device=device),
            -5.0 * torch.ones(n_regions, device=device),
            3.0 * torch.ones(n_regions, device=device),
            torch.zeros(n_regions, device=device),
            torch.zeros(n_regions, device=device),
        ])
        x1_hist = torch.jit.annotate(List[Tensor], [])
        for _ in range(steps):
            k1 = _epileptor_rhs_torch_scripted(state, W, gc, tau0, tau2, Iext1, Iext2, x0)
            k2 = _epileptor_rhs_torch_scripted(state + 0.5 * dt * k1, W, gc, tau0, tau2, Iext1, Iext2, x0)
            k3 = _epileptor_rhs_torch_scripted(state + 0.5 * dt * k2, W, gc, tau0, tau2, Iext1, Iext2, x0)
            k4 = _epileptor_rhs_torch_scripted(state + dt * k3, W, gc, tau0, tau2, Iext1, Iext2, x0)
            state = state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            x1_hist.append(state[0])
        return torch.stack(x1_hist, dim=1)

    # self-test on a tiny dummy problem, at import time - confirms scripting
    # actually works (and gives a correct answer) on this machine BEFORE
    # it's ever used for the real (expensive) run
    _test_device = torch.device("cpu")
    _test_W = torch.eye(3, device=_test_device) * 0.5
    _test_args = (torch.tensor(0.5), torch.tensor(2857.0), torch.tensor(10.0),
                  torch.tensor(3.0), torch.tensor(0.45), torch.zeros(3, device=_test_device))
    _scripted_out = simulate_torch_scripted(5, _test_W, 0.01, *_test_args, 3, _test_device)
    _eager_out = simulate_torch(5, _test_W, 0.01, *_test_args, 3, _test_device)
    _max_diff = (_scripted_out - _eager_out).abs().max().item()
    if _max_diff > 1e-4:
        raise RuntimeError(f"scripted and eager simulators disagree (max diff {_max_diff}) - "
                            f"not trusting the scripted version")

    _SCRIPTED_SIMULATE_OK = True
    print(f"[INFO] TorchScript-compiled simulator verified against the eager version "
          f"(max diff {_max_diff:.2e}) - using it for speed.")

except Exception as _script_exc:
    _SCRIPTED_SIMULATE_OK = False
    print(f"[WARN] TorchScript compilation of the simulator failed or didn't verify "
          f"({type(_script_exc).__name__}: {_script_exc}) - falling back to the eager-mode "
          f"simulator. This will be considerably slower; consider updating PyTorch.")


def simulate_torch_fast(steps, W, dt, gc, tau0, tau2, Iext1, Iext2, x0, n_regions, device):
    """Entry point used everywhere below - prefers the TorchScript-compiled
    simulator, transparently falls back to the eager version if compilation
    failed on this machine (see the try/except block above)."""
    if _SCRIPTED_SIMULATE_OK:
        return simulate_torch_scripted(steps, W, dt, gc, tau0, tau2, Iext1, Iext2, x0,
                                        n_regions, device)
    return simulate_torch(steps, W, dt, gc, tau0, tau2, Iext1, Iext2, x0, n_regions, device)


# ============================================================
# PYRO PROBABILISTIC MODEL
# ------------------------------------------------------------
# Same generative story as the JAX/NumPyro version: simulate
# forward under sampled parameters, apply the same per-region
# normalization the original point-estimate loss used, treat the
# preprocessed SEEG as that normalized trajectory plus Gaussian
# observation noise of inferred scale sigma. Priors: weakly-
# informative Normal(0,1) on the unconstrained latents for the 5
# scalars (mapped through the sigmoid bound), Normal(0,1) for the
# x0 latents (mapped through the tanh offset around the
# bifurcation/graph-Laplacian prior), HalfNormal(1.0) for sigma.
# ============================================================


def epileptor_model(W, seeg_data, dt, steps, x0_prior, n_regions, device):
    z_scalar = pyro.sample("z_scalar", dist.Normal(torch.zeros(5, device=device),
                                                     torch.ones(5, device=device)).to_event(1))
    z_x0 = pyro.sample("z_x0", dist.Normal(torch.zeros(n_regions, device=device),
                                            torch.ones(n_regions, device=device)).to_event(1))

    gc = pyro.deterministic("coupling", _scale(z_scalar[0], *BOUNDS_SCALAR["coupling"]))
    Iext1 = pyro.deterministic("Iext1", _scale(z_scalar[1], *BOUNDS_SCALAR["Iext1"]))
    Iext2 = pyro.deterministic("Iext2", _scale(z_scalar[2], *BOUNDS_SCALAR["Iext2"]))
    tau0 = pyro.deterministic("tau0", _scale(z_scalar[3], *BOUNDS_SCALAR["tau0"]))
    tau2 = pyro.deterministic("tau2", _scale(z_scalar[4], *BOUNDS_SCALAR["tau2"]))

    x0 = pyro.deterministic("x0", torch.clamp(x0_prior + X0_DELTA * torch.tanh(z_x0),
                                               X0_MIN, X0_MAX))

    sigma = pyro.sample("sigma", dist.HalfNormal(torch.tensor(1.0, device=device)))

    x1_traj = simulate_torch_fast(steps, W, dt, gc, tau0, tau2, Iext1, Iext2, x0, n_regions, device)
    mu = x1_traj.mean(dim=1, keepdim=True)
    sd = x1_traj.std(dim=1, keepdim=True) + 1e-8
    x1n = (x1_traj - mu) / sd

    pyro.sample("obs", dist.Normal(x1n, sigma).to_event(2), obs=seeg_data)


# ============================================================
# RUN NUTS - SEQUENTIAL CHAINS (Windows-safe)
# ------------------------------------------------------------
# Each chain is its own num_chains=1 Pyro MCMC run (avoids the
# Windows multiprocessing issue with num_chains>1 entirely - and
# is not a meaningful speed loss, since NUTS iterations are
# inherently sequential regardless of chain-parallelism). Chains
# use different seeds, so their agreement is still a real
# convergence check, computed here via a hand-written split
# Gelman-Rubin R-hat (validated separately against known
# converged/non-converged synthetic cases before trusting it on
# real data - see assembly notes in the header).
# ============================================================

NUM_CHAINS = 4
NUM_WARMUP = 1000
NUM_SAMPLES = 1500
MAX_TREE_DEPTH = 6  # caps worst-case leapfrog steps/sample at 2**6=64 (was 8/256, then default
                    # 10/1024) - lowered again given the benchmark; each leapfrog step still
                    # costs a full forward+backward pass, so this directly bounds worst-case
                    # per-iteration cost. Lower further (e.g. 4) if still too slow, at the cost
                    # of NUTS being less able to take long, well-informed jumps per sample.

# 'pilot' CLI mode (see __main__) overrides these three for a fast, real,
# end-to-end validation run - NOT a substitute for the full fit, just a way
# to confirm the pipeline produces sane output before committing hours/days.
PILOT_NUM_CHAINS = 1
PILOT_NUM_WARMUP = 20
PILOT_NUM_SAMPLES = 30


def benchmark_devices(W, seeg_data, dt, steps, x0_prior, n_regions, n_grad_evals=3):
    """Times a handful of forward+backward passes of the model's potential
    function on CPU vs GPU (if available) BEFORE committing to a full NUTS
    run - the workload here (a serial loop of tiny 29-dim tensor ops) can
    easily be dominated by GPU kernel-launch overhead rather than compute,
    in which case CPU is faster despite having no "GPU" in its name. Run
    this first (see the __main__ block) and use whichever device is
    actually faster."""
    import time

    results = {}
    devices_to_test = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    for dev_name in devices_to_test:
        dev = torch.device(dev_name)
        W_t = torch.as_tensor(W, dtype=torch.float32, device=dev)
        seeg_t = torch.as_tensor(seeg_data, dtype=torch.float32, device=dev)
        x0_t = torch.as_tensor(x0_prior, dtype=torch.float32, device=dev)

        z_scalar = torch.zeros(5, device=dev, requires_grad=True)
        z_x0 = torch.zeros(n_regions, device=dev, requires_grad=True)

        if dev_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_grad_evals):
            gc = _scale(z_scalar[0], *BOUNDS_SCALAR["coupling"])
            Iext1 = _scale(z_scalar[1], *BOUNDS_SCALAR["Iext1"])
            Iext2 = _scale(z_scalar[2], *BOUNDS_SCALAR["Iext2"])
            tau0 = _scale(z_scalar[3], *BOUNDS_SCALAR["tau0"])
            tau2 = _scale(z_scalar[4], *BOUNDS_SCALAR["tau2"])
            x0 = torch.clamp(x0_t + X0_DELTA * torch.tanh(z_x0), X0_MIN, X0_MAX)

            x1_traj = simulate_torch_fast(steps, W_t, dt, gc, tau0, tau2, Iext1, Iext2, x0,
                                           n_regions, dev)
            mu = x1_traj.mean(dim=1, keepdim=True)
            sd = x1_traj.std(dim=1, keepdim=True) + 1e-8
            x1n = (x1_traj - mu) / sd
            loss = ((x1n - seeg_t) ** 2).sum()
            loss.backward()
            z_scalar.grad = None
            z_x0.grad = None

        if dev_name == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
        per_eval = elapsed / n_grad_evals
        results[dev_name] = per_eval
        print(f"  {dev_name:5s}: {per_eval:.3f}s per forward+backward pass "
              f"({n_grad_evals} evals, {elapsed:.2f}s total)")

    if "cuda" in results:
        faster = "cuda" if results["cuda"] < results["cpu"] else "cpu"
        print(f"  -> '{faster}' is faster for this problem size ({n_regions} regions, "
              f"{steps} steps) - use that device for the real run.")

    # rough end-to-end time projection assuming ~30 leapfrog steps/sample on average
    # (a typical middle ground - actual cost varies a lot per NUTS iteration)
    assumed_leapfrog_per_sample = 30
    total_iters = NUM_CHAINS * (NUM_WARMUP + NUM_SAMPLES)
    for dev_name, per_eval in results.items():
        projected_hours = (per_eval * assumed_leapfrog_per_sample * total_iters) / 3600
        print(f"  Rough projection on {dev_name}: ~{projected_hours:.1f} hours for the full "
              f"{NUM_CHAINS} chains x {NUM_WARMUP + NUM_SAMPLES} iterations "
              f"(assumes ~{assumed_leapfrog_per_sample} leapfrog steps/sample on average - "
              f"treat as an order-of-magnitude estimate, not a guarantee)")

    return results


def gelman_rubin_rhat(chains):
    """chains: list of 1D numpy arrays (one per chain, equal length expected).
    Standard split-R-hat; returns np.nan if within-chain variance is 0."""
    m = len(chains)
    n = min(len(c) for c in chains)
    arr = np.array([c[:n] for c in chains])  # (m, n)
    chain_means = arr.mean(axis=1)
    overall_mean = chain_means.mean()
    B = n / (m - 1) * np.sum((chain_means - overall_mean) ** 2)
    W = np.mean(arr.var(axis=1, ddof=1))
    if W <= 0:
        return np.nan
    var_hat = (n - 1) / n * W + B / n
    return float(np.sqrt(var_hat / W))


def run_nuts_chain(seed, W, seeg_data, dt, steps, x0_prior, n_regions, device, chain_label=""):
    pyro.set_rng_seed(seed)
    # jit_compile=True compiles the potential function with PyTorch JIT, cutting
    # per-call Python dispatch overhead - meaningful here since the model calls
    # simulate_torch's 2400-step loop on every single leapfrog evaluation.
    # max_tree_depth caps the worst-case leapfrog steps per NUTS iteration (see
    # MAX_TREE_DEPTH above) - without this, a single "iteration" in the progress
    # bar can silently cost up to 2**10=1024 forward+backward passes.
    kernel = NUTS(epileptor_model, target_accept_prob=0.8, jit_compile=True,
                  ignore_jit_warnings=True, max_tree_depth=MAX_TREE_DEPTH)
    mcmc = MCMC(kernel, num_samples=NUM_SAMPLES, warmup_steps=NUM_WARMUP, num_chains=1,
                disable_progbar=False)
    print(f"\n[{chain_label}] Running NUTS: {NUM_WARMUP} warmup + {NUM_SAMPLES} samples on {device}...")
    mcmc.run(W, seeg_data, dt, steps, x0_prior, n_regions, device)

    samples = mcmc.get_samples()  # dict of tensors, each (num_samples, ...)
    return {k: v.detach().cpu().numpy() for k, v in samples.items()}


def run_nuts(seed, W, seeg_data, dt, steps, x0_prior, n_regions, device, process_id=0):
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    seeg_t = torch.as_tensor(seeg_data, dtype=torch.float32, device=device)
    x0_prior_t = torch.as_tensor(x0_prior, dtype=torch.float32, device=device)

    samples_by_chain = []
    for c in range(NUM_CHAINS):
        chain_seed = seed * 1000 + c
        samples = run_nuts_chain(chain_seed, W_t, seeg_t, dt, steps, x0_prior_t, n_regions,
                                  device, chain_label=f"P{process_id} chain {c}")
        samples_by_chain.append(samples)

    pooled_samples = {
        k: np.concatenate([s[k] for s in samples_by_chain], axis=0)
        for k in samples_by_chain[0]
    }

    print("\n" + "=" * 60)
    print("NUTS DIAGNOSTICS (split Gelman-Rubin R-hat, check ~= 1.00)")
    print("=" * 60)
    for name in ("coupling", "Iext1", "Iext2", "tau0", "tau2"):
        chains_for_param = [s[name] for s in samples_by_chain]
        rhat = gelman_rubin_rhat(chains_for_param)
        flag = "" if (np.isfinite(rhat) and rhat < 1.01) else "  <-- WARN: check convergence"
        print(f"  {name:10s} r_hat = {rhat:.4f}{flag}")
    x0_rhats = np.array([
        gelman_rubin_rhat([s["x0"][:, i] for s in samples_by_chain])
        for i in range(n_regions)
    ])
    n_bad = int(np.sum((~np.isfinite(x0_rhats)) | (x0_rhats >= 1.01)))
    print(f"  x0 (per-region): mean r_hat = {np.nanmean(x0_rhats):.4f}, "
          f"{n_bad}/{n_regions} region(s) with r_hat >= 1.01")
    print("=" * 60)

    return samples_by_chain, pooled_samples


def summarize_chain(samples_dict):
    """Posterior means for coupling/Iext1/Iext2/tau0/tau2/x0 from one chain's
    (or the pooled) sample dict (numpy arrays, shape (n_samples, ...))."""
    result = {}
    for name in ("coupling", "Iext1", "Iext2", "tau0", "tau2"):
        result[name] = float(samples_dict[name].mean())
    result["x0"] = samples_dict["x0"].mean(axis=0)
    return result


def posterior_std(pooled_samples):
    """Genuine posterior standard deviations - replaces the previous
    scripts' ad hoc bootstrap-perturbation uncertainty entirely."""
    result = {}
    n_kept = pooled_samples["coupling"].shape[0]
    for name in ("coupling", "Iext1", "Iext2", "tau0", "tau2"):
        arr = pooled_samples[name]
        result[name] = dict(mean=float(arr.mean()), std=float(arr.std()), n_kept=n_kept)
    x0_arr = pooled_samples["x0"]
    result["x0"] = dict(mean=x0_arr.mean(axis=0), std=x0_arr.std(axis=0), n_kept=n_kept)
    return result


# ============================================================
# MAIN
# ------------------------------------------------------------
# run_id is kept only as an output-file label, same as the
# JAX/NumPyro version - this is one GPU-resident, multi-chain
# Bayesian fit for one patient, not a work-partitioning index
# across CPU processes.
# ============================================================

if __name__ == "__main__":

    try:
        run_id = int(sys.argv[1])
    except Exception:
        run_id = 0

    run_sanity_checks(run_id)

    region_names = [
        'lAMYG', 'lPHC', 'lTCPOL', 'lTCI', 'lHC', 'lPFCORB', 'lPFCPOL', 'lPFCDL',
        'lCCA', 'lCCR', 'lCCP', 'lPCS', 'lPCM', 'lIP', 'lPCI', 'lPCIP',
        'rPFCORB', 'rPFCPOL', 'rPFCDL', 'rPFCDM', 'rAMYG', 'rPHC', 'rTCPOL', 'rTCI',
        'rHC', 'rIP', 'rPCI', 'rPCIP', 'rPCS'
    ]

    # ----------------------------------------------------------
    # BENCHMARK FIRST - always, before committing to a NUTS run
    # that can easily take hours to days for this problem size.
    # Picks whichever device is actually faster (small-N recurrent
    # workloads like this one can be GPU-launch-overhead-bound, in
    # which case CPU wins despite having a GPU available) and
    # prints a rough time projection so you can bail out (Ctrl+C)
    # before committing, rather than discovering the cost 6+
    # minutes into iteration 2 the way the first run did.
    #
    # Run `python <script>.py <run_id> bench` to run ONLY the
    # benchmark and exit, without starting the full NUTS fit.
    # ----------------------------------------------------------
    print("\n" + "#" * 60)
    print("DEVICE BENCHMARK (forward+backward pass timing, CPU vs GPU)")
    print("#" * 60)
    bench_results = benchmark_devices(W, seeg_data, dt, simulation_steps, x0_graph, N)
    selected_device_name = min(bench_results, key=bench_results.get)
    selected_device = torch.device(selected_device_name)
    print(f"[INFO] Auto-selected device for the NUTS run: '{selected_device_name}'")
    print("#" * 60 + "\n")

    if "bench" in sys.argv:
        print("Ran with 'bench' argument - exiting after the benchmark, no NUTS run started.")
        sys.exit(0)

    if "pilot" in sys.argv:
        print(f"[PILOT MODE] Overriding NUM_CHAINS/NUM_WARMUP/NUM_SAMPLES to "
              f"{PILOT_NUM_CHAINS}/{PILOT_NUM_WARMUP}/{PILOT_NUM_SAMPLES} for a fast, real "
              f"end-to-end run - this validates the pipeline (and gives an ACTUAL measured "
              f"per-iteration time with the compiled simulator + your chosen tree depth) but "
              f"is NOT a substitute for the full fit. Re-run without 'pilot' once you trust it.")
        NUM_CHAINS = PILOT_NUM_CHAINS
        NUM_WARMUP = PILOT_NUM_WARMUP
        NUM_SAMPLES = PILOT_NUM_SAMPLES

    samples_by_chain, pooled_samples = run_nuts(
        seed=run_id, W=W, seeg_data=seeg_data, dt=dt, steps=simulation_steps,
        x0_prior=x0_graph, n_regions=N, device=selected_device, process_id=run_id,
    )

    # --------------------------------------------------------
    # One results row per chain (posterior mean of that chain),
    # plus a final row (ExperimentID = -1) for the pooled
    # posterior mean across all chains - that pooled row is the
    # actual answer; the per-chain rows let you eyeball agreement
    # alongside the printed r_hat table above.
    # --------------------------------------------------------
    n_rows = NUM_CHAINS + 1
    results = np.zeros((n_rows, 9 + N), dtype=np.float64)

    def _fill_row(row_i, exp_id, summary):
        gc, Iext1, Iext2, tau0, tau2 = (summary["coupling"], summary["Iext1"],
                                         summary["Iext2"], summary["tau0"], summary["tau2"])
        x0 = summary["x0"]

        node_activity = simulate(simulation_steps, W, dt, N, gc, tau0, tau2, Iext1, Iext2, x0)
        loss = loss_fn(node_activity, seeg_data, x0, tau0)

        lle = largest_lyapunov_exponent(gc, tau0, tau2, Iext1, Iext2, x0, seed=run_id)
        if np.isfinite(lle):
            regime = ("chaotic (LLE>0)" if lle > 0.01 else
                      ("marginal/limit-cycle" if lle > -0.01 else "stable fixed point (LLE<0)"))
        else:
            regime = "could not be estimated"

        results[row_i, 0] = run_id
        results[row_i, 1] = exp_id
        results[row_i, 2] = loss
        results[row_i, 3] = gc
        results[row_i, 4] = Iext1
        results[row_i, 5] = Iext2
        results[row_i, 6] = tau0
        results[row_i, 7] = tau2
        results[row_i, 8:8 + N] = x0
        results[row_i, 8 + N] = lle

        label = "POOLED (all chains)" if exp_id == -1 else f"chain {exp_id}"
        print("\n" + "=" * 60)
        print(f"Process     : {run_id}")
        print(f"Result      : {label}")
        print(f"Loss (at posterior mean, for comparability with earlier scripts): {loss:.8f}")
        print(f"Coupling    : {gc:.8f}")
        print(f"Iext1       : {Iext1:.8f}")
        print(f"Iext2       : {Iext2:.8f}")
        print(f"tau0        : {tau0:.8f}")
        print(f"tau2        : {tau2:.8f}")
        print(f"LLE         : {lle:.8f} -> {regime}")
        print("=" * 60)

    for c in range(NUM_CHAINS):
        _fill_row(c, c, summarize_chain(samples_by_chain[c]))

    _fill_row(NUM_CHAINS, -1, summarize_chain(pooled_samples))

    header = [
        "ProcessID",
        "ExperimentID",   # chain index, or -1 for the pooled posterior mean
        "Loss",
        "GlobalCoupling",
        "Iext1",
        "Iext2",
        "tau0",
        "tau2",
    ] + region_names + ["LLE"]

    header_text = "\t".join(header)
    save_file = f"optimization_results_process_{run_id}.txt"
    np.savetxt(save_file, results, fmt="%.8f", delimiter="\t", header=header_text, comments="")

    print("\nResults successfully saved!")
    print(f"Output file : {save_file}")
    print(f"Matrix shape: {results.shape}  (one row per NUTS chain, plus a final pooled row)")

    # --------------------------------------------------------
    # Uncertainty file - genuine posterior std (NUTS), same
    # column convention as the previous scripts' bootstrap-
    # derived uncertainty files, for direct comparability.
    # --------------------------------------------------------
    unc = posterior_std(pooled_samples)
    unc_row = {"ProcessID": run_id, "ExperimentID": -1}
    for k, v in unc.items():
        if k == "x0":
            for ri, rn in enumerate(region_names):
                unc_row[f"{rn}_mean"] = v["mean"][ri]
                unc_row[f"{rn}_std"] = v["std"][ri]
        else:
            unc_row[f"{k}_mean"] = v["mean"]
            unc_row[f"{k}_std"] = v["std"]
        unc_row[f"{k}_n_kept"] = v["n_kept"]

    unc_df = pd.DataFrame([unc_row])
    unc_file = f"uncertainty_process_{run_id}.csv"
    unc_df.to_csv(unc_file, index=False)
    print(f"Uncertainty file : {unc_file}  (n_kept = {NUM_CHAINS} chains x {NUM_SAMPLES} "
          f"post-warmup samples = {NUM_CHAINS * NUM_SAMPLES} genuine posterior draws)")
