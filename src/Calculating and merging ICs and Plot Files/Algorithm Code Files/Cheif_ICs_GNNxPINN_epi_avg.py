"""
epileptor_gnn_node.py
------------------------
GNN (graph-structural parameter prior) + adjoint-method Neural ODE
integration of your REAL, verified Epileptor equations + Monte Carlo (LHS
pre-screening + post-hoc bootstrap uncertainty).

WHY THIS DESIGN (not a pure integrator-free PINN):
Your system has a huge timescale separation - tau0~2857 (slow permittivity)
vs. fast spiking dynamics - over a ~100s window. A network that maps
t -> state directly (no integrator) has to represent both scales in one
function approximator, which is a known failure mode for plain PINNs on
stiff/chaotic systems (spectral bias). Instead, the ODE stays exactly as
your verified equations (no representation risk for the dynamics), and
only the PARAMETERS are learned, via the GNN. The integration itself uses
torchdiffeq's ADJOINT method, which is the actual upgrade over a manually-
unrolled RK4:
  - O(1) memory regardless of step count (adjoint solves a second backward
    ODE instead of storing every intermediate state)
  - adaptive step size (dopri5) - small steps near fast transients, large
    steps where the dynamics are smooth
  - still fully differentiable end-to-end: GNN -> parameters -> ODE solve
    -> loss -> backprop, in one graph

CLEANUP NOTES (what changed vs. the version you gave me - the GNN
architecture, ODE equations, adjoint integration, training loop, LHS
screening logic, and bootstrap-uncertainty procedure are byte-for-byte
the same algorithm; only the following were touched):
  1. `load_data()` called into an undefined `seeg_utils` module. Replaced
     with the same mne-based EDF loading already verified in your other
     script, applied to the IDENTICAL input files (weights_avg.npy,
     avg_clean_seeg.edf) - this is a dependency fix, not an algorithm change.
  2. The dead, commented-out first `integrate()` definition (superseded by
     the adjoint_params version right below it) was deleted.
  3. A redundant no-op (`BOUNDS[k if k != "coupling" else "coupling"]`) was
     simplified to `BOUNDS[k]` - identical behavior.
  4. Parallel-across-CPU wrapper added, using the exact same architecture
     as the previous (CMA/DE) script: sys.argv[1] -> run_id, a fixed
     n_cores, a total_runs, and `experiments = range(run_id, total_runs,
     n_cores)`. Launch this file once per core (run_id = 0..n_cores-1),
     exactly as before.
  5. Each "experiment" in that loop = one full run of YOUR pipeline (LHS
     screen -> fully train the kept seeds -> keep the best -> bootstrap
     uncertainty). To make repetitions differ instead of being identical
     copies, the LHS sampler's seed is now derived from exp_id instead of
     being hardcoded to 0 - the sampling method and screening logic
     themselves are unchanged.
  6. Progress display switched to per-process tqdm bars (position=run_id),
     matching the previous script's style, instead of periodic print()s.
  7. The main results file now has the SAME name pattern, column layout,
     and tab-delimited np.savetxt style as the previous script
     (optimization_results_process_<run_id>.txt). The bootstrap-uncertainty
     output this algorithm additionally produces (which the previous
     script has no equivalent of) is written to its own secondary file
     instead of changing that shared format.
  8. device is forced to CPU and torch.set_num_threads(1), mirroring the
     previous script's explicit CPU choice - required so that n_cores
     independent OS processes don't all try to grab every core via
     torch's internal thread pool.

Requires: torch, torchdiffeq, numpy, pandas, scipy, mne, tqdm
  pip install torchdiffeq

NOT execution-tested in this environment (no torch/torchdiffeq available
here, no network access to install them). Written carefully against your
verified equations and the documented torchdiffeq API - sanity-check the
first run's loss curve before trusting results.
"""
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import qmc  # Latin Hypercube Sampling
import mne
from tqdm import tqdm

try:
    from torchdiffeq import odeint_adjoint as odeint
except ImportError:
    raise ImportError("pip install torchdiffeq")

# Forced CPU + single thread per process: n_cores independent OS processes
# are the unit of parallelism here (same as the previous script), so each
# process should use ~1 core, not spawn its own internal thread pool.
device = torch.device("cpu")
torch.set_num_threads(1)

WEIGHTS_PATH = r"C:\Users\Arpit\PYTHON\Pipe_line_Project\weights_avg.npy"
EDF_PATH = r"C:\Users\Arpit\PYTHON\Pipe_line_Project\avg_clean_seeg.edf"
REGION_NAMES = [
    'lAMYG', 'lPHC', 'lTCPOL', 'lTCI', 'lHC', 'lPFCORB', 'lPFCPOL', 'lPFCDL',
    'lCCA', 'lCCR', 'lCCP', 'lPCS', 'lPCM', 'lIP', 'lPCI', 'lPCIP',
    'rPFCORB', 'rPFCPOL', 'rPFCDL', 'rPFCDM', 'rAMYG', 'rPHC', 'rTCPOL',
    'rTCI', 'rHC', 'rIP', 'rPCI', 'rPCIP', 'rPCS',
]
N = len(REGION_NAMES)
STORE_EVERY = 25
N_SAMPLES = 2400
ODE_METHOD = "dopri5"       # adaptive - switch to "rk4" (fixed step) if this struggles with stiffness

BOUNDS = dict(x0=(-4.0, -0.2), coupling=(0.05, 3.5), Iext1=(2.8, 3.5),
              Iext2=(0.2, 0.7), tau0=(1000.0, 5000.0), tau2=(7.0, 12.0))

# ============================================================
# 1. LIGHTWEIGHT GRAPH ATTENTION LAYER (pure PyTorch, no torch_geometric)
# ------------------------------------------------------------
# Deliberately not using torch_geometric: it's one more dependency that can
# fail to install cleanly. With only 29 nodes and a dense-ish weighted
# graph, a hand-written weighted attention layer is simple, has zero extra
# dependencies, and is not a meaningful capability loss at this scale.
# UNCHANGED from your version.
# ============================================================


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Linear(2 * out_dim, 1)
        self.norm = nn.LayerNorm(out_dim)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, h, adj):
        """h: (N, in_dim), adj: (N, N) structural weights (used as an
        additive attention bias, so anatomically stronger edges get more
        weight without hard-masking weak ones to zero)."""
        Wh = self.W(h)  # (N, out_dim)
        N_ = Wh.shape[0]
        Wh_i = Wh.unsqueeze(1).expand(N_, N_, -1)
        Wh_j = Wh.unsqueeze(0).expand(N_, N_, -1)
        e = self.attn(torch.cat([Wh_i, Wh_j], dim=-1)).squeeze(-1)  # (N,N)
        e = e + torch.log(adj + 1e-6)  # structural connectivity biases attention
        alpha = torch.softmax(e, dim=1)
        out = alpha @ Wh
        return self.norm(torch.nn.functional.gelu(out) + self.skip(h))


class GNNParameterPrior(nn.Module):
    """Connectivity + regional sEEG stats -> Epileptor parameters. UNCHANGED."""

    def __init__(self, in_features, hidden=64):
        super().__init__()
        self.gat1 = GraphAttentionLayer(in_features, hidden)
        self.gat2 = GraphAttentionLayer(hidden, hidden)
        self.x0_head = nn.Sequential(nn.Linear(hidden, 32), nn.GELU(), nn.Linear(32, 1))
        self.global_head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 5))

    def forward(self, node_features, adj):
        h = self.gat1(node_features, adj)
        h = self.gat2(h, adj)
        x0_raw = self.x0_head(h).squeeze(-1)                       # (N,)
        graph_embed = h.mean(dim=0, keepdim=True)                  # (1, hidden)
        g_raw = self.global_head(graph_embed).squeeze(0)           # (5,)

        def scale(raw, lo, hi):
            return lo + torch.sigmoid(raw) * (hi - lo)

        x0 = scale(x0_raw, *BOUNDS["x0"])
        coupling = scale(g_raw[0], *BOUNDS["coupling"])
        iext1 = scale(g_raw[1], *BOUNDS["Iext1"])
        iext2 = scale(g_raw[2], *BOUNDS["Iext2"])
        tau0 = scale(g_raw[3], *BOUNDS["tau0"])
        tau2 = scale(g_raw[4], *BOUNDS["tau2"])
        return dict(x0=x0, coupling=coupling, Iext1=iext1, Iext2=iext2, tau0=tau0, tau2=tau2)

# ============================================================
# 2. EPILEPTOR ODE (torch, autograd-compatible) - UNCHANGED
# ============================================================


class EpileptorODE(nn.Module):
    """
    Wraps your real epileptor_rhs() for torchdiffeq. State is a single flat
    tensor of shape (5*N,) = concat(x1,y1,z,x2,y2), each length N - required
    because torchdiffeq's state must be a single tensor (or a tuple, but a
    flat tensor is simplest here).
    """

    def __init__(self, weights, x0, coupling, iext1, iext2, tau0, tau2, Ks=0.0):
        super().__init__()
        self.register_buffer("W", weights)
        self.x0, self.coupling = x0, coupling
        self.Iext1, self.Iext2 = iext1, iext2
        self.tau0, self.tau2 = tau0, tau2
        self.Ks = Ks

    def forward(self, t, state):
        x1, y1, z, x2, y2 = state.view(5, N)
        row_sum = self.W.sum(dim=1)
        coupling_input = self.coupling * (self.W @ x1 - row_sum * x1)

        f1 = torch.where(x1 < 0, x1 ** 3 - 3 * x1 ** 2, (x2 - 0.6 * (z - 4.0) ** 2) * x1)
        f2 = torch.where(x2 < -0.25, torch.zeros_like(x2), 6 * (x2 + 0.25))

        dx1 = y1 - f1 - z + self.Iext1 + coupling_input
        dy1 = 1 - 5 * x1 ** 2 - y1
        dz = (4 * (x1 - self.x0) - z - self.Ks * coupling_input) / self.tau0
        g = 0.1 * x1
        dx2 = -y2 + x2 - x2 ** 3 + self.Iext2 + 2 * g - 0.3 * (z - 3.5)
        dy2 = (-y2 + f2) / self.tau2

        return torch.cat([dx1, dy1, dz, dx2, dy2])


def integrate(weights, params, t_eval, method=ODE_METHOD):
    """Runs the adjoint ODE solve. t_eval: 1D tensor of evaluation times
    (seconds). Returns x1 trajectory, shape (N, len(t_eval))."""
    ode = EpileptorODE(weights, params["x0"], params["coupling"], params["Iext1"],
                        params["Iext2"], params["tau0"], params["tau2"]).to(t_eval.device)
    state0 = torch.cat([torch.zeros(N), -5.0 * torch.ones(N), 3.0 * torch.ones(N),
                         torch.zeros(N), torch.zeros(N)]).to(t_eval.device)

    # adjoint_params must be passed explicitly: x0/coupling/Iext1/Iext2/tau0/tau2
    # are non-leaf tensors coming from the GNN, not registered nn.Parameters of
    # EpileptorODE, so odeint_adjoint's default (func.parameters()) would find
    # nothing to backprop into and silently detach the whole GNN from the loss.
    adjoint_params = tuple(
        p for p in (params["x0"], params["coupling"], params["Iext1"],
                    params["Iext2"], params["tau0"], params["tau2"])
        if p.requires_grad
    )

    traj = odeint(ode, state0, t_eval, method=method, rtol=1e-4, atol=1e-6,
                  adjoint_params=adjoint_params)  # (T, 5N)
    x1 = traj[:, :N].T  # (N, T)
    return x1

# ============================================================
# 3. DATA
# ------------------------------------------------------------
# Same input files as always (weights_avg.npy, avg_clean_seeg.edf), same
# preprocessing (trim to 60000 samples, decimate by STORE_EVERY, z-score
# per region) - loaded with mne directly instead of the undefined
# seeg_utils module.
# ============================================================


def load_data():
    w = np.load(WEIGHTS_PATH).astype(np.float32)
    w = w / w.max()
    weights = torch.tensor(w, dtype=torch.float32, device=device)

    raw = mne.io.read_raw_edf(EDF_PATH, preload=True, verbose=False)
    native_fs = raw.info["sfreq"]
    dt = STORE_EVERY / native_fs

    real_np = raw.get_data()
    real_np = real_np[:, :60000][:, ::STORE_EVERY][:, :N_SAMPLES].astype(np.float32)
    real_np = (real_np - real_np.mean(axis=1, keepdims=True)) / (real_np.std(axis=1, keepdims=True) + 1e-8)
    real = torch.tensor(real_np, dtype=torch.float32, device=device)

    assert real.shape[0] == N
    print("EDF shape (regions, timepoints):", tuple(real.shape))

    t_eval = torch.arange(real.shape[1], dtype=torch.float32, device=device) * dt

    degree = (w > 0).sum(axis=1).astype(np.float32)
    strength = w.sum(axis=1).astype(np.float32)
    sig_mean = real.mean(dim=1).cpu().numpy()
    sig_std = real.std(dim=1).cpu().numpy()
    node_features = np.stack([degree, strength, sig_mean, sig_std], axis=1)
    node_features = (node_features - node_features.mean(0)) / (node_features.std(0) + 1e-8)
    node_features = torch.tensor(node_features, dtype=torch.float32, device=device)

    return weights, real, t_eval, node_features

# ============================================================
# 4. MONTE CARLO PRE-SCREENING (Latin Hypercube) - UNCHANGED
# ------------------------------------------------------------
# Screens GNN random-init seeds + a short (5-10 step) integration window,
# not full 100s runs - cheap. Keeps the best few seeds to fully train.
# `base_seed` is the only addition: it lets different pipeline repetitions
# (different exp_id, see run_pipeline below) screen a DIFFERENT candidate
# pool, instead of every repetition re-screening the identical 40 seeds.
# The LHS method and the ranking/keep logic themselves are unchanged.
# ============================================================


def lhs_screen_seeds(weights, real, t_eval_short, node_features, n_candidates=40, keep=5, base_seed=0):
    sampler = qmc.LatinHypercube(d=1, seed=base_seed)
    seeds = (sampler.random(n_candidates)[:, 0] * 100000).astype(int)

    scored = []
    for seed in seeds:
        torch.manual_seed(int(seed))
        gnn = GNNParameterPrior(node_features.shape[1]).to(device)
        with torch.no_grad():
            params = gnn(node_features, weights)
            try:
                x1 = integrate(weights, params, t_eval_short)
                x1n = (x1 - x1.mean(dim=1, keepdim=True)) / (x1.std(dim=1, keepdim=True) + 1e-8)
                loss = torch.mean((x1n - real[:, :len(t_eval_short)]) ** 2).item()
            except Exception:
                loss = float("inf")
        scored.append((loss, int(seed)))

    scored.sort(key=lambda x: x[0])
    print(f"  [base_seed={base_seed}] LHS seed screen (short window) - best 5:", scored[:5])
    return [s for _, s in scored[:keep]]

# ============================================================
# 5. TRAINING (one seed; run_pipeline below calls this once per
#    kept seed) - UNCHANGED algorithm. Progress display switched
#    to a tqdm bar (position=process_id) to match the previous
#    script's style instead of periodic print()s.
# ============================================================


def run_experiment(seed, weights, real, t_eval, node_features, epochs=300, lr=5e-4, process_id=0):
    torch.manual_seed(seed)
    gnn = GNNParameterPrior(node_features.shape[1]).to(device)
    optimizer = torch.optim.Adam(gnn.parameters(), lr=lr)

    loss_history, mean_loss_history = [], []
    best_loss, best_result = float("inf"), None

    epoch_bar = tqdm(total=epochs, desc=f"P{process_id} Seed{seed}", position=process_id, leave=True, dynamic_ncols=True)

    for epoch in range(epochs):
        optimizer.zero_grad()
        params = gnn(node_features, weights)
        x1 = integrate(weights, params, t_eval)
        x1n = (x1 - x1.mean(dim=1, keepdim=True)) / (x1.std(dim=1, keepdim=True) + 1e-8)

        mse = torch.mean((x1n - real) ** 2)
        corr = 1.0 - torch.mean(x1n * real)
        loss = 0.5 * mse + 0.5 * corr

        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        loss_history.append(loss_val)
        mean_loss_history.append(float(np.mean(loss_history[-20:])))  # running mean, last 20

        if loss_val < best_loss:
            best_loss = loss_val
            best_result = {k: v.detach().cpu().numpy().copy() if v.dim() > 0
                            else v.item() for k, v in params.items()}
            best_result["loss"] = best_loss

        epoch_bar.set_postfix({"loss": f"{loss_val:.5f}", "mean20": f"{mean_loss_history[-1]:.5f}",
                                "best": f"{best_loss:.5f}"})
        epoch_bar.update(1)

    epoch_bar.close()
    return best_result, loss_history, mean_loss_history, gnn

# ============================================================
# 6. POST-HOC MONTE CARLO UNCERTAINTY - UNCHANGED
# ------------------------------------------------------------
# Cheap: forward-only ODE solves, no backward pass needed.
# ============================================================


def bootstrap_uncertainty(weights, best_result, t_eval, real, n_perturb=200, rel_noise=0.03):
    base = {k: torch.tensor(v, dtype=torch.float32, device=device)
            for k, v in best_result.items() if k != "loss"}
    samples = {k: [] for k in base}
    for _ in range(n_perturb):
        perturbed = {k: v * (1 + rel_noise * torch.randn_like(v)) for k, v in base.items()}
        for k in ("coupling", "Iext1", "Iext2", "tau0", "tau2"):
            lo, hi = BOUNDS[k]
            perturbed[k] = perturbed[k].clamp(lo, hi)
        perturbed["x0"] = perturbed["x0"].clamp(*BOUNDS["x0"])
        with torch.no_grad():
            x1 = integrate(weights, perturbed, t_eval)
            x1n = (x1 - x1.mean(dim=1, keepdim=True)) / (x1.std(dim=1, keepdim=True) + 1e-8)
            loss = torch.mean((x1n - real) ** 2).item()
        if loss < 2 * best_result["loss"]:  # keep only plausible perturbations
            for k, v in perturbed.items():
                samples[k].append(v.cpu().numpy())

    summary = {}
    for k, vals in samples.items():
        arr = np.array(vals)
        summary[k] = dict(mean=arr.mean(axis=0), std=arr.std(axis=0), n_kept=len(vals))
    return summary

# ============================================================
# 7. ONE FULL GNN-PRIOR PIPELINE RUN
# ------------------------------------------------------------
# Exactly the algorithm your original main script ran once: LHS
# pre-screen -> fully train the kept seeds -> keep the best ->
# bootstrap uncertainty around it. Wrapping it in a function lets
# the parallel-across-cores loop below (identical in spirit to
# the previous script) drive many independent repetitions of it.
# ============================================================


def run_pipeline(exp_id, weights, real, t_eval, node_features, process_id=0,
                  n_candidates=40, keep=5, epochs=300, n_perturb=200):

    t_eval_short = t_eval[:100]

    good_seeds = lhs_screen_seeds(weights, real, t_eval_short, node_features,
                                   n_candidates=n_candidates, keep=keep, base_seed=exp_id)

    best_overall = None
    for seed in good_seeds:
        t0 = time.perf_counter()
        best_result, _, _, _ = run_experiment(seed, weights, real, t_eval, node_features,
                                               epochs=epochs, process_id=process_id)
        wall_s = time.perf_counter() - t0
        print(f"  [P{process_id} exp{exp_id}] seed={seed} done in {wall_s:.1f}s, loss={best_result['loss']:.5f}")

        if best_overall is None or best_result["loss"] < best_overall["loss"]:
            best_overall = best_result

    uncertainty = bootstrap_uncertainty(weights, best_overall, t_eval, real, n_perturb=n_perturb)

    return best_overall, uncertainty

# ============================================================
# MAIN - parallel across CPU cores, same architecture as the
# previous (CMA/DE) script: launch this file once per core
# (python epileptor_gnn_node.py 0, ...1, ... n_cores-1), each
# process handles its own slice of `total_runs` full-pipeline
# repetitions and writes its own results file.
# ============================================================

if __name__ == "__main__":

    try:
        run_id = int(sys.argv[1])
    except Exception:
        run_id = 0

    n_cores = 24
    # NOTE: each "experiment" here is a FULL pipeline (an n_candidates=40
    # LHS screen + fully training `keep=5` seeds for 300 epochs each + a
    # 200-sample bootstrap) - far more expensive per unit than the previous
    # script's single 500-epoch Adam fit. Defaulting total_runs to n_cores
    # (one full pipeline per core). Time a single repetition before raising
    # this - raising it re-uses the exact same range(run_id, total_runs,
    # n_cores) mechanism as before, so it needs no other code changes.
    total_runs = n_cores

    experiments = list(range(run_id, total_runs, n_cores))

    weights, real, t_eval, node_features = load_data()

    results = np.zeros((len(experiments), 8 + N), dtype=np.float64)
    uncertainty_rows = []

    for i, exp_id in enumerate(experiments):

        best_overall, uncertainty = run_pipeline(exp_id, weights, real, t_eval, node_features,
                                                   process_id=run_id)

        results[i, 0] = run_id
        results[i, 1] = exp_id
        results[i, 2] = best_overall["loss"]
        results[i, 3] = best_overall["coupling"]
        results[i, 4] = best_overall["Iext1"]
        results[i, 5] = best_overall["Iext2"]
        results[i, 6] = best_overall["tau0"]
        results[i, 7] = best_overall["tau2"]
        results[i, 8:] = best_overall["x0"]

        print("\n" + "=" * 60)
        print(f"Process     : {run_id}")
        print(f"Experiment  : {exp_id}")
        print(f"Loss        : {best_overall['loss']:.8f}")
        print(f"Coupling    : {best_overall['coupling']:.8f}")
        print(f"Iext1       : {best_overall['Iext1']:.8f}")
        print(f"Iext2       : {best_overall['Iext2']:.8f}")
        print(f"tau0        : {best_overall['tau0']:.8f}")
        print(f"tau2        : {best_overall['tau2']:.8f}")
        print("=" * 60)

        unc_row = {"ProcessID": run_id, "ExperimentID": exp_id}
        for k, v in uncertainty.items():
            if k == "x0":
                for ri, rn in enumerate(REGION_NAMES):
                    unc_row[f"{rn}_mean"] = v["mean"][ri]
                    unc_row[f"{rn}_std"] = v["std"][ri]
            else:
                unc_row[f"{k}_mean"] = float(v["mean"])
                unc_row[f"{k}_std"] = float(v["std"])
            unc_row[f"{k}_n_kept"] = v["n_kept"]
        uncertainty_rows.append(unc_row)

    # --------------------------------------------------------
    # Main results file - same header/layout/np.savetxt style as
    # the previous script.
    # --------------------------------------------------------
    header = [
        "ProcessID", "ExperimentID", "Loss", "GlobalCoupling", "Iext1", "Iext2", "tau0", "tau2",
    ] + REGION_NAMES
    header_text = "\t".join(header)

    save_file = f"optimization_results_process_{run_id}.txt"
    np.savetxt(save_file, results, fmt="%.8f", delimiter="\t", header=header_text, comments="")

    print("\nResults successfully saved!")
    print(f"Output file : {save_file}")
    print(f"Matrix shape: {results.shape}")

    # --------------------------------------------------------
    # Secondary file: bootstrap-uncertainty summary. This is
    # information this algorithm produces that the previous
    # script's has no equivalent of, so it gets its own file
    # rather than changing the shared results format above.
    # --------------------------------------------------------
    unc_df = pd.DataFrame(uncertainty_rows)
    unc_file = f"uncertainty_process_{run_id}.csv"
    unc_df.to_csv(unc_file, index=False)
    print(f"Uncertainty file : {unc_file}")