# ============================================================
# PATIENT-SPECIFIC EPILEPTOR INVERSION
# ALTERNATIVE, GRADIENT-FREE METHOD
# + SANITY CHECKS + BOOTSTRAP UNCERTAINTY + LYAPUNOV STABILITY
#
# WHY THIS REPLACES THE ORIGINAL BPTT/ADAM APPROACH
# ------------------------------------------------------------
# The Epileptor is a chaotic / relaxation-oscillator system.
# Back-propagating through ~500 epochs x thousands of RK4 steps
# means differentiating through a long, Lyapunov-unstable
# numerical chain -> gradients routinely vanish or explode, and
# the 29 x0's are fit essentially blind (random init, 34-dim
# gradient descent). This version instead uses:
#
#   1) NONLINEAR DYNAMICS (purely numerical, no autograd):
#      - a bifurcation analysis of the single, uncoupled
#        Epileptor node: the fixed-point cubic is solved with
#        np.roots, and stability is classified from the 2x2
#        fast-subsystem Jacobian trace/determinant (standard
#        singular-perturbation treatment, z slow / (x1,y1) fast).
#      - a data-driven Epileptogenicity Index (EI), the classic
#        Bartolomei et al. (2008) fast/slow band-power-ratio +
#        onset-time measure, computed directly from the SEEG.
#      The EI of every region is mapped onto the model's OWN
#      numerically-located bifurcation point -> a physically
#      grounded x0 estimate, with ZERO optimization iterations.
#
#   2) COMPLEX SYSTEMS / GRAPH THEORY:
#      - node strength & eigenvector centrality of the connectome
#      - graph-Laplacian-regularized smoothing of the per-region
#        x0 estimate: solve (I + lambda*L) x0 = x0_raw, so the
#        excitability map respects network topology instead of
#        treating every region independently.
#
#   3) PURELY NUMERICAL, DERIVATIVE-FREE GLOBAL OPTIMIZATION:
#      - only the 5 scalar dynamical parameters (global_coupling,
#        Iext1, Iext2, tau0, tau2), plus a SMALL bounded
#        correction around the graph/bifurcation x0 prior, are
#        still fit against the data.
#      - fit with CMA-ES (if installed) or scipy's differential
#        evolution otherwise - both zeroth-order / evolutionary-
#        computation methods acting on the forward RK4 simulator
#        as a black box. No autograd, no vanishing/exploding
#        gradients, trivially reproducible.
#
# WHAT'S NEW IN THIS VERSION (vs. the previous bifurcation/CMA
# script - the connectome loading, EI computation, bifurcation
# analysis, graph-Laplacian smoothing, RK4 simulator, loss, and
# CMA-ES/DE optimization are all UNCHANGED):
#
#   A) SANITY CHECKS (`run_sanity_checks`) - a pre-flight pass,
#      run once by process 0 only, that checks the connectome,
#      the preprocessed SEEG, the EI values, the located
#      bifurcation point, the clipped x0 prior, the RK4 dt
#      against the fastest system timescale, and does a short
#      smoke-test forward simulation to catch NaN/Inf blow-ups
#      before any optimization time is spent. Prints PASS/WARN/
#      FAIL per check; does not stop execution on its own (the
#      original script had no equivalent gate).
#
#   B) BOOTSTRAP UNCERTAINTY (`bootstrap_uncertainty`) - after
#      CMA-ES/DE converges, perturbs the fitted scalars and x0
#      by a small relative noise, re-simulates forward-only (no
#      re-optimization - cheap), and keeps only perturbations
#      whose loss stays within 2x the best loss, exactly the
#      acceptance rule the GNN/adjoint script used. Written to
#      its own uncertainty_process_<run_id>.csv, matching that
#      script's column layout, so the two pipelines' outputs are
#      directly comparable.
#
#   C) LARGEST LYAPUNOV EXPONENT (`largest_lyapunov_exponent`) -
#      Benettin's method: integrate two trajectories under the
#      SAME fitted parameters from a slightly perturbed initial
#      condition, periodically renormalize the separation vector
#      back to a small epsilon, and accumulate the log growth
#      rate. LLE > 0 -> chaotic / seizure-like sensitivity to
#      initial conditions; LLE ~ 0 -> marginal / limit-cycle;
#      LLE < 0 -> the fitted parameters settle to a stable fixed
#      point (worth checking if you expected seizure dynamics).
#      Appended as an extra column in the main results file.
#
# INPUT / OUTPUT
#   DATA (unchanged):
#     weights.npy / weights_avg.npy   (29 x 29 connectome)
#     avg_clean_seeg.edf              (29-channel SEEG)
#   OUTPUT:
#     optimization_results_process_<run_id>.txt  (same header/layout
#       as before, PLUS one new trailing "LLE" column)
#     uncertainty_process_<run_id>.csv  (NEW - mean/std/n_kept per
#       parameter, same layout convention as the GNN script's file)
#
# PARALLELISM: UNCHANGED - one independent process per CPU core,
# each sweeping its own slice of the 100 experiments (seeds).
# ============================================================

import sys
import numpy as np
from scipy.optimize import differential_evolution
from tqdm import tqdm
import mne
import pandas as pd

try:
    import cma
    HAVE_CMA = True
except ImportError:
    HAVE_CMA = False

print("Using CMA-ES" if HAVE_CMA else "cma package not found - falling back to scipy differential_evolution")

# ============================================================
# LOAD CONNECTOME
# ============================================================

weights = np.load(r"C:\Users\Arpit\PYTHON\Pipe_line_Project\weights_avg.npy").astype(np.float64)

weights = weights / np.max(weights)

W = weights

N = W.shape[0]

print("Regions:", N)

# ============================================================
# LOAD EMPIRICAL DATA
#
# Preprocessing is IDENTICAL to the original pipeline (same
# clipping to 60000 samples, same store_every decimation, same
# per-region z-scoring). The only addition: we keep a copy of
# the FULL-RATE signal around too, because the Epileptogenicity
# Index below needs high-frequency content that the store_every
# decimation would otherwise alias away.
# ============================================================

store_every = 25

edf_file = r"C:\Users\Arpit\PYTHON\Pipe_line_Project\avg_clean_seeg.edf"

raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)

seeg_data_np = raw.get_data()

print(seeg_data_np.shape)

seeg_data_np = seeg_data_np[:, 0:60000]

print(seeg_data_np.shape)

sfreq = raw.info["sfreq"]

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
# PART 5 - DERIVATIVE-FREE GLOBAL OPTIMIZATION
#
# Only the 5 scalar dynamical parameters, plus a SMALL bounded
# correction around the graph/bifurcation x0 prior, are still fit
# against the empirical SEEG. No gradients / no autograd anywhere
# below - the simulator is used purely as a black-box forward
# model, evaluated by CMA-ES (preferred, if installed) or
# scipy's differential_evolution (fallback).
#
# TUNING: popsize / maxiter below trade optimization quality for
# wall-clock time - the bounded, theory-informed search space
# means you can typically use much smaller values here than a
# blind global search would need. Adjust to your time budget.
# ============================================================

X0_DELTA = 0.4  # +/- search window around the theory-derived x0 prior

BOUNDS_SCALAR = [
    (0.05, 3.50),       # global_coupling
    (2.8, 3.5),         # Iext1
    (0.2, 0.7),         # Iext2
    (1000.0, 5000.0),   # tau0
    (7.0, 12.0),        # tau2
]


def unpack(params):
    gc, Iext1, Iext2, tau0, tau2 = params[:5]
    x0 = np.clip(params[5:], X0_MIN, X0_MAX)
    return gc, Iext1, Iext2, tau0, tau2, x0


def objective(params):
    gc, Iext1, Iext2, tau0, tau2, x0 = unpack(params)
    node_activity = simulate(simulation_steps, W, dt, N, gc, tau0, tau2, Iext1, Iext2, x0)
    return loss_fn(node_activity, seeg_data, x0, tau0)


# ============================================================
# NEW - SANITY CHECKS
# ------------------------------------------------------------
# A pre-flight pass over everything computed above BEFORE any
# optimization time is spent. Each check prints [INFO]/[WARN]/
# [FAIL]; FAIL means something is very likely broken (NaNs,
# shape mismatches, an out-of-bounds prior). WARN means "worth a
# human look" but not necessarily wrong (e.g. an unusually placed
# bifurcation point can be legitimate for a different Iext1).
# Run once (by process 0) rather than by all 24 processes, since
# it only checks data/derivations shared across all of them.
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
    fastest_tau = min(BOUNDS_SCALAR[4][0], 1.0)  # min tau2 bound vs. O(1) fast subsystem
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

    # 8. process/core assignment sanity
    if run_id >= 24:
        print(f"[WARN] run_id={run_id} >= n_cores=24; this process will be assigned zero "
              f"experiments (range(run_id, total_runs, n_cores) will be empty)")

    print("#" * 60)
    print("SANITY CHECKS: " + ("ALL PASSED" if ok else "ONE OR MORE FAILURES - review before trusting results"))
    print("#" * 60 + "\n")
    return ok


# ============================================================
# NEW - BOOTSTRAP UNCERTAINTY
# ------------------------------------------------------------
# Mirrors the acceptance rule used in the GNN/adjoint script's
# `bootstrap_uncertainty`: perturb the fitted scalars and x0 by
# a small relative Gaussian noise, re-simulate forward-only (no
# re-optimization - cheap, just RK4 forward passes), and keep
# only perturbations whose loss stays within 2x the best loss
# found by CMA-ES/DE. Reports mean/std/n_kept per parameter, so
# you can see which of the 5 scalars and 29 x0's are tightly vs.
# loosely constrained by this fit.
# ============================================================


def bootstrap_uncertainty(best_params, best_loss, n_perturb=200, rel_noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    gc0, Iext1_0, Iext2_0, tau0_0, tau2_0, x0_0 = unpack(best_params)
    base_scalars = np.array([gc0, Iext1_0, Iext2_0, tau0_0, tau2_0])

    kept_scalars = []
    kept_x0 = []

    for _ in range(n_perturb):
        pert_scalars = base_scalars * (1 + rel_noise * rng.standard_normal(5))
        for j, (lo, hi) in enumerate(BOUNDS_SCALAR):
            pert_scalars[j] = np.clip(pert_scalars[j], lo, hi)

        pert_x0 = x0_0 * (1 + rel_noise * rng.standard_normal(N))
        pert_x0 = np.clip(pert_x0, X0_MIN, X0_MAX)

        gc, Iext1, Iext2, tau0, tau2 = pert_scalars
        try:
            node_activity = simulate(simulation_steps, W, dt, N, gc, tau0, tau2, Iext1, Iext2, pert_x0)
            loss = loss_fn(node_activity, seeg_data, pert_x0, tau0)
        except Exception:
            continue

        if np.isfinite(loss) and loss < 2 * best_loss:
            kept_scalars.append(pert_scalars)
            kept_x0.append(pert_x0)

    result = {}
    scalar_names = ["coupling", "Iext1", "Iext2", "tau0", "tau2"]
    if kept_scalars:
        arr = np.array(kept_scalars)
        for j, name in enumerate(scalar_names):
            result[name] = dict(mean=float(arr[:, j].mean()), std=float(arr[:, j].std()),
                                 n_kept=len(kept_scalars))
    else:
        for name in scalar_names:
            result[name] = dict(mean=float("nan"), std=float("nan"), n_kept=0)

    if kept_x0:
        arr = np.array(kept_x0)
        result["x0"] = dict(mean=arr.mean(axis=0), std=arr.std(axis=0), n_kept=len(kept_x0))
    else:
        result["x0"] = dict(mean=np.full(N, np.nan), std=np.full(N, np.nan), n_kept=0)

    return result


# ============================================================
# NEW - LARGEST LYAPUNOV EXPONENT (Benettin's method)
# ------------------------------------------------------------
# Estimates whether the FITTED parameters put the network in a
# chaotic regime (LLE > 0, sensitive dependence on initial
# conditions - consistent with seizure-like dynamics), a
# marginal/limit-cycle regime (LLE ~ 0), or a regime that damps
# back to a stable fixed point (LLE < 0 - if you expected
# seizure activity, a negative LLE is a red flag that the fit
# found a non-seizing solution that merely matches summary
# statistics of the data).
#
# Method: integrate a reference trajectory and a companion
# trajectory started `eps` away (same fitted parameters), both
# with the SAME RK4 stepper used everywhere else in this script.
# Every `renorm_every` steps, measure how far apart they've
# drifted, accumulate log(separation / eps), then rescale the
# companion back to distance eps along the same direction
# (keeps the linearization valid). The time-averaged log growth
# rate is the estimate of the largest Lyapunov exponent, in units
# of 1/second (since dt is in seconds).
#
# NOTE: this is deliberately independent of `simulate()` (which
# only tracks x1) - Lyapunov divergence must be measured on the
# FULL state (x1,y1,z,x2,y2) since the standard RK4 update in
# `simulate` isn't factored to return two trajectories at once.
# ============================================================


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


def run_experiment(seed, process_id=0):
    rng = np.random.default_rng(seed)

    x0_bounds = [
        (max(X0_MIN, x0_graph[i] - X0_DELTA), min(X0_MAX, x0_graph[i] + X0_DELTA))
        for i in range(N)
    ]
    bounds = BOUNDS_SCALAR + x0_bounds

    init_guess = np.concatenate((
        [rng.uniform(0.3, 0.6), 3.0, 0.45, 2857.0, 10.0],
        x0_graph,
    ))

    if HAVE_CMA:
        n_gen = 100
        es = cma.CMAEvolutionStrategy(
            init_guess.tolist(),
            0.25,
            {
                "bounds": [[b[0] for b in bounds], [b[1] for b in bounds]],
                "seed": seed,
                "maxiter": n_gen,
                "popsize": 14,
                "verbose": -9,
            },
        )

        best_loss = np.inf
        best_params = init_guess

        pbar = tqdm(total=n_gen, desc=f"P{process_id} Exp{seed}", position=process_id, leave=True, dynamic_ncols=True)
        gen = 0
        while not es.stop():
            solutions = es.ask()
            fitnesses = [objective(np.array(s)) for s in solutions]
            es.tell(solutions, fitnesses)

            gen_best = min(fitnesses)
            if gen_best < best_loss:
                best_loss = gen_best
                best_params = np.array(solutions[int(np.argmin(fitnesses))])

            gen += 1
            pbar.set_postfix({"gen": gen, "best": f"{best_loss:.5f}"})
            pbar.update(1)
        pbar.close()

    else:
        n_iter = 100
        pbar = tqdm(total=n_iter, desc=f"P{process_id} Exp{seed}", position=process_id, leave=True, dynamic_ncols=True)

        def cb(xk, convergence):
            pbar.update(1)
            pbar.set_postfix({"convergence": f"{convergence:.4f}"})

        result = differential_evolution(
            objective,
            bounds=bounds,
            seed=seed,
            maxiter=n_iter,
            popsize=6,
            tol=1e-6,
            mutation=(0.4, 1.0),
            recombination=0.7,
            polish=True,
            workers=1,      # keep parallelism at the process level, same as original
            callback=cb,
            init="latinhypercube",
            x0=init_guess,
        )
        pbar.close()
        best_loss = result.fun
        best_params = result.x

    gc, Iext1, Iext2, tau0, tau2, x0 = unpack(best_params)

    # NEW: stability check on the fitted parameters
    lle = largest_lyapunov_exponent(gc, tau0, tau2, Iext1, Iext2, x0, seed=seed)
    if np.isfinite(lle):
        regime = "chaotic (LLE>0)" if lle > 0.01 else ("marginal/limit-cycle" if lle > -0.01 else "stable fixed point (LLE<0)")
        print(f"  [P{process_id} exp{seed}] Largest Lyapunov exponent: {lle:.5f} 1/s -> {regime}")
    else:
        print(f"  [P{process_id} exp{seed}] Largest Lyapunov exponent: could not be estimated (NaN)")

    # NEW: bootstrap uncertainty around the fitted solution
    uncertainty = bootstrap_uncertainty(best_params, best_loss, seed=seed)

    return {
        "loss": best_loss,
        "coupling": gc,
        "Iext1": Iext1,
        "Iext2": Iext2,
        "tau0": tau0,
        "tau2": tau2,
        "x0": x0,
        "lle": lle,
        "uncertainty": uncertainty,
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:
        run_id = int(sys.argv[1])
    except Exception:
        run_id = 0

    n_cores = 24
    total_runs = 100

    # Run the sanity-check pass once (process 0 only) - it only checks data
    # and derivations that are identical and already computed for every
    # process, so there's no value in 24 processes printing it 24 times.
    if run_id == 0:
        run_sanity_checks(run_id)

    experiments = list(range(run_id, total_runs, n_cores))

    # --------------------------------------------------------
    # Brain region names (must match the order of x0)
    # --------------------------------------------------------
    region_names = [
        'lAMYG', 'lPHC', 'lTCPOL', 'lTCI', 'lHC', 'lPFCORB', 'lPFCPOL', 'lPFCDL',
        'lCCA', 'lCCR', 'lCCP', 'lPCS', 'lPCM', 'lIP', 'lPCI', 'lPCIP',
        'rPFCORB', 'rPFCPOL', 'rPFCDL', 'rPFCDM', 'rAMYG', 'rPHC', 'rTCPOL', 'rTCI',
        'rHC', 'rIP', 'rPCI', 'rPCIP', 'rPCS'
    ]

    # --------------------------------------------------------
    # Results matrix: 8 scalar columns + N x0 values + 1 LLE column (NEW)
    # --------------------------------------------------------
    results = np.zeros((len(experiments), 9 + N), dtype=np.float64)
    uncertainty_rows = []

    for i, exp_id in enumerate(experiments):

        result = run_experiment(seed=exp_id, process_id=run_id)

        results[i, 0] = run_id
        results[i, 1] = exp_id
        results[i, 2] = result["loss"]
        results[i, 3] = result["coupling"]
        results[i, 4] = result["Iext1"]
        results[i, 5] = result["Iext2"]
        results[i, 6] = result["tau0"]
        results[i, 7] = result["tau2"]
        results[i, 8:8 + N] = result["x0"]
        results[i, 8 + N] = result["lle"]

        print("\n" + "=" * 60)
        print(f"Process     : {run_id}")
        print(f"Experiment  : {exp_id}")
        print(f"Loss        : {result['loss']:.8f}")
        print(f"Coupling    : {result['coupling']:.8f}")
        print(f"Iext1       : {result['Iext1']:.8f}")
        print(f"Iext2       : {result['Iext2']:.8f}")
        print(f"tau0        : {result['tau0']:.8f}")
        print(f"tau2        : {result['tau2']:.8f}")
        print(f"LLE         : {result['lle']:.8f}")
        print("=" * 60)

        # NEW: accumulate uncertainty summary row (same column convention as
        # the GNN/adjoint script's uncertainty_process_<run_id>.csv)
        unc_row = {"ProcessID": run_id, "ExperimentID": exp_id}
        for k, v in result["uncertainty"].items():
            if k == "x0":
                for ri, rn in enumerate(region_names):
                    unc_row[f"{rn}_mean"] = v["mean"][ri]
                    unc_row[f"{rn}_std"] = v["std"][ri]
            else:
                unc_row[f"{k}_mean"] = v["mean"]
                unc_row[f"{k}_std"] = v["std"]
            unc_row[f"{k}_n_kept"] = v["n_kept"]
        uncertainty_rows.append(unc_row)

    header = [
        "ProcessID",
        "ExperimentID",
        "Loss",
        "GlobalCoupling",
        "Iext1",
        "Iext2",
        "tau0",
        "tau2",
    ] + region_names + ["LLE"]

    header_text = "\t".join(header)

    save_file = f"optimization_results_process_{run_id}.txt"

    np.savetxt(
        save_file,
        results,
        fmt="%.8f",
        delimiter="\t",
        header=header_text,
        comments=""
    )

    print("\nResults successfully saved!")
    print(f"Output file : {save_file}")
    print(f"Matrix shape: {results.shape}")

    # --------------------------------------------------------
    # NEW: uncertainty summary file, same convention as the
    # GNN/adjoint script's uncertainty_process_<run_id>.csv
    # --------------------------------------------------------
    unc_df = pd.DataFrame(uncertainty_rows)
    unc_file = f"uncertainty_process_{run_id}.csv"
    unc_df.to_csv(unc_file, index=False)
    print(f"Uncertainty file : {unc_file}")