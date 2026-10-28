# ============================================================
# PATIENT-SPECIFIC EPILEPTOR INVERSION -- TRUE PINN METHOD
#
# This is a genuinely different ML method from the RK4/direct-parameter
# scripts: instead of numerically integrating the ODEs step by step and
# backpropagating through the rollout, a neural network learns a
# CONTINUOUS function of time (per region) whose autograd derivatives
# are trained to satisfy the Epileptor ODEs (physics loss), while its
# x1(t) output is trained to match the SEEG recording (data loss).
#
# Meant to run in PARALLEL to your GD / L-BFGS / direct-Adam methods,
# not replace them -- same physical parameters, same data, same output
# format, different optimization mechanics entirely.
#
# KEY FIXES vs. the earlier PINN draft (File 2):
#   1. dt is computed from the real sampling rate (store_every / sfreq),
#      not hardcoded to 0.001. That bug silently mis-scaled every
#      physics residual before.
#   2. The 5 physics-residual terms (dx1,dy1,dz,dx2,dy2) are balanced
#      with LEARNED uncertainty weighting (Kendall et al., 2018) instead
#      of fixed weights of 1.0 -- the dz/dt term is naturally ~1000x
#      smaller in scale (it's divided by tau0 ~ 1000-5000), so a fixed
#      weight of 1.0 effectively means the network never has to satisfy
#      that equation. Uncertainty weighting lets training find the
#      right balance automatically instead of you hand-tuning it.
#   3. MESH-FREE MINIBATCH COLLOCATION: instead of evaluating the full
#      trajectory (thousands of steps) every epoch, this samples a small
#      random batch of time points per step. This is the actual reason
#      PINNs can be faster than RK4-rollout methods, and it directly
#      addresses the 150-hr runtime you hit with the RK4 approach.
#
# USAGE:
#   python epileptor_pinn_fit.py 0                  # normal run
#   python epileptor_pinn_fit.py --check             # self-check only, no training
#   python epileptor_pinn_fit.py 0 --epochs 5000 --batch_times 64
# ============================================================

import argparse
import math
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import mne

device = "cpu"
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ============================================================
# SIREN NETWORK  (continuous function of time -> 5 state vars)
# ============================================================

class SineLayer(nn.Module):
    """Standard SIREN layer (Sitzmann et al., 2020)."""

    def __init__(self, in_features, out_features, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights(in_features)

    def _init_weights(self, in_features):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_features
            else:
                bound = math.sqrt(6.0 / in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class StateNet(nn.Module):
    """
    Maps (t, region_embedding) -> raw 5-dim state (x1, y1, z, x2, y2).
    The hard-IC envelope is applied OUTSIDE this network (see evaluate_state).
    """

    def __init__(self, embed_dim, hidden=128, n_layers=4, omega_0=30.0):
        super().__init__()
        layers = [SineLayer(1 + embed_dim, hidden, is_first=True, omega_0=omega_0)]
        for _ in range(n_layers - 1):
            layers.append(SineLayer(hidden, hidden, omega_0=omega_0))
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 5)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden) / omega_0
            self.out.weight.uniform_(-bound, bound)

    def forward(self, t, embed):
        x = torch.cat([t.unsqueeze(-1), embed], dim=-1)
        return self.out(self.net(x))


# ============================================================
# PHYSICAL PARAMETERS  (same bounds/reparameterization as before)
# ============================================================

class PhysicalParameters(nn.Module):

    BOUNDS = {
        "x0": (-3.0, -0.2),
        "coupling": (0.05, 2.50),
        "tau0": (2000.0, 3500.0),
        "tau2": (7.0, 14.0),
        "Iext1": (2.5, 4.0),
        "Iext2": (0.0, 0.7),
    }

    def __init__(self, N, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        init_x0 = -2.5 + 0.3 * torch.randn(N, generator=g)
        init_coupling = torch.empty(()).uniform_(0.2, 0.8, generator=g)
        init_tau0 = (2857 * (1.2 + 0.5 * torch.randn((), generator=g))).clamp(2000.0, 3500.0)
        init_tau2 = 10 * (1 + 0.01 * torch.randn((), generator=g))
        init_Iext1 = 3.0 + 0.05 * torch.randn((), generator=g)
        init_Iext2 = 0.45 + 0.05 * torch.randn((), generator=g)

        self.x0_raw = nn.Parameter(self._inv_sigmoid(init_x0, *self.BOUNDS["x0"]))
        self.coupling_raw = nn.Parameter(self._inv_sigmoid(init_coupling, *self.BOUNDS["coupling"]))
        self.tau0_raw = nn.Parameter(self._inv_sigmoid(init_tau0, *self.BOUNDS["tau0"]))
        self.tau2_raw = nn.Parameter(self._inv_sigmoid(init_tau2, *self.BOUNDS["tau2"]))
        self.Iext1_raw = nn.Parameter(self._inv_sigmoid(init_Iext1, *self.BOUNDS["Iext1"]))
        self.Iext2_raw = nn.Parameter(self._inv_sigmoid(init_Iext2, *self.BOUNDS["Iext2"]))

    @staticmethod
    def _inv_sigmoid(value, lo, hi):
        frac = torch.clamp((value - lo) / (hi - lo), 1e-4, 1 - 1e-4)
        return torch.log(frac / (1 - frac))

    @staticmethod
    def _constrain(raw, lo, hi):
        return lo + (hi - lo) * torch.sigmoid(raw)

    def x0(self):       return self._constrain(self.x0_raw, *self.BOUNDS["x0"])
    def coupling(self): return self._constrain(self.coupling_raw, *self.BOUNDS["coupling"])
    def tau0(self):     return self._constrain(self.tau0_raw, *self.BOUNDS["tau0"])
    def tau2(self):     return self._constrain(self.tau2_raw, *self.BOUNDS["tau2"])
    def Iext1(self):    return self._constrain(self.Iext1_raw, *self.BOUNDS["Iext1"])
    def Iext2(self):    return self._constrain(self.Iext2_raw, *self.BOUNDS["Iext2"])


# ============================================================
# BATCHED EPILEPTOR RHS  (operates on (B, N) tensors)
# ============================================================

def epileptor_rhs_batched(x1, y1, z, x2, y2, W, degree, coupling, tau0, tau2, Iext1, Iext2, x0):
    """
    x1,y1,z,x2,y2 : (B, N)
    W             : (N, N) connectome
    degree        : (N,) = W.sum(dim=1)
    coupling, tau0, tau2, Iext1, Iext2 : scalars
    x0            : (N,)
    returns dx1,dy1,dz,dx2,dy2 each (B, N)
    """
    coupling_input = torch.matmul(x1, W.T) - degree.unsqueeze(0) * x1
    coupling_input = coupling * coupling_input

    f1 = torch.where(x1 < 0, x1 ** 3 - 3 * x1 ** 2, (x2 - 0.6 * (z - 4.0) ** 2) * x1)
    f2 = torch.where(x2 < -0.25, torch.zeros_like(x2), 6 * (x2 + 0.25))

    dx1 = y1 - f1 - z + Iext1 + coupling_input
    dy1 = 1 - 5 * x1 ** 2 - y1
    dz = (4 * (x1 - x0.unsqueeze(0)) - z) / tau0

    g = 0.1 * x1
    dx2 = -y2 + x2 - x2 ** 3 + Iext2 + 2 * g - 0.3 * (z - 3.5)
    dy2 = (-y2 + f2) / tau2

    return dx1, dy1, dz, dx2, dy2


# ============================================================
# HARD-IC STATE EVALUATION WITH AUTOGRAD DERIVATIVES
# ============================================================

def evaluate_state_and_derivatives(net, embed, t_batch, N, ic_tensor, ic_tau, need_grad=True):
    """
    t_batch: (B,) time values (no grad needed on input; leaf grad is created here)
    ic_tensor: (N, 5) initial conditions per region
    Returns:
        state: (B, N, 5)
        derivs: dict of (B, N) tensors for dx1,dy1,dz,dx2,dy2 (None if need_grad=False)
    """
    B = t_batch.shape[0]

    t_expand = t_batch.unsqueeze(1).repeat(1, N).reshape(-1)   # (B*N,)
    if need_grad:
        t_expand = t_expand.clone().detach().requires_grad_(True)

    region_idx = torch.arange(N, device=t_batch.device).repeat(B)  # (B*N,)
    emb = embed(region_idx)                                        # (B*N, embed_dim)

    raw = net(t_expand, emb)                                       # (B*N, 5)

    ic = ic_tensor[region_idx]                                     # (B*N, 5)
    envelope = 1.0 - torch.exp(-t_expand.unsqueeze(1) / ic_tau)     # (B*N, 1), hard IC at t=0
    state_flat = ic + envelope * raw                                # (B*N, 5)

    derivs = None
    if need_grad:
        derivs = {}
        names = ["dx1", "dy1", "dz", "dx2", "dy2"]
        for k, name in enumerate(names):
            grad_k = torch.autograd.grad(
                state_flat[:, k].sum(), t_expand, create_graph=True, retain_graph=True
            )[0]
            derivs[name] = grad_k.reshape(B, N)

    state = state_flat.reshape(B, N, 5)
    return state, derivs, t_expand


# ============================================================
# SELF-CHECK: verify autograd derivatives against finite differences
# ============================================================

def self_check(net, embed, ic_tensor, ic_tau, N, device, eps=1e-4):
    print("\n=== SELF-CHECK: autograd derivative vs finite difference ===")
    torch.manual_seed(0)
    t0 = torch.rand(4, device=device) * 2.0 + 0.1  # a few random interior times

    state0, derivs, _ = evaluate_state_and_derivatives(net, embed, t0, N, ic_tensor, ic_tau, need_grad=True)

    with torch.no_grad():
        state_plus, _, _ = evaluate_state_and_derivatives(net, embed, t0 + eps, N, ic_tensor, ic_tau, need_grad=False)
        state_minus, _, _ = evaluate_state_and_derivatives(net, embed, t0 - eps, N, ic_tensor, ic_tau, need_grad=False)
        fd = (state_plus - state_minus) / (2 * eps)   # (B, N, 5)

    names = ["dx1", "dy1", "dz", "dx2", "dy2"]
    max_err = 0.0
    for k, name in enumerate(names):
        err = (derivs[name] - fd[:, :, k]).abs().max().item()
        max_err = max(max_err, err)
        print(f"  {name}: max |autograd - finite_diff| = {err:.6e}")

    status = "PASS" if max_err < 1e-2 else "FAIL"
    print(f"  --> {status} (threshold 1e-2)")
    print("=== END SELF-CHECK ===\n")
    return max_err < 1e-2


# ============================================================
# LOSS  (uncertainty-weighted physics residuals + data term)
# ============================================================

class UncertaintyWeights(nn.Module):
    """Learned log-variance weights (Kendall et al. 2018) for 6 loss terms:
    dx1, dy1, dz, dx2, dy2, data."""

    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(6))

    def combine(self, losses):
        # losses: list of 6 scalar tensors, same order as log_vars
        total = 0.0
        for i, l in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total = total + precision * l + self.log_vars[i]
        return total


def compute_losses(net, embed, params, unc_weights, W, degree,
                    ic_tensor, ic_tau, seeg_data, dt, T, N,
                    batch_times_phys, batch_times_data, device):

    T_max = (T - 1) * dt

    # ---- physics loss: random mesh-free collocation times ----
    t_phys = torch.rand(batch_times_phys, device=device) * T_max
    state, derivs, _ = evaluate_state_and_derivatives(net, embed, t_phys, N, ic_tensor, ic_tau, need_grad=True)

    x1, y1, z, x2, y2 = state[:, :, 0], state[:, :, 1], state[:, :, 2], state[:, :, 3], state[:, :, 4]

    rhs = epileptor_rhs_batched(
        x1, y1, z, x2, y2, W, degree,
        params.coupling(), params.tau0(), params.tau2(), params.Iext1(), params.Iext2(), params.x0(),
    )
    rhs_names = ["dx1", "dy1", "dz", "dx2", "dy2"]

    residual_losses = []
    for name, rhs_val in zip(rhs_names, rhs):
        residual_losses.append(torch.mean((derivs[name] - rhs_val) ** 2))

    # ---- data loss: random minibatch of actual SEEG sample times ----
    idx = torch.randint(0, T, (batch_times_data,), device=device)
    t_data = idx.float() * dt
    state_data, _, _ = evaluate_state_and_derivatives(net, embed, t_data, N, ic_tensor, ic_tau, need_grad=False)
    model_x1 = state_data[:, :, 0].T  # (N, batch_times_data)

    model_x1 = model_x1 - torch.mean(model_x1, dim=1, keepdim=True)
    model_x1 = model_x1 / (torch.std(model_x1, dim=1, keepdim=True) + 1e-8)

    target = seeg_data[:, idx]
    data_loss = torch.mean((model_x1 - target) ** 2)

    all_losses = residual_losses + [data_loss]
    total_loss = unc_weights.combine(all_losses)

    # small regularizers (unweighted, kept tiny -- same spirit as earlier scripts)
    reg_loss = 0.0001 * torch.mean(params.x0() ** 2) + 1e-5 * (params.tau0() - 2857.0) ** 2
    total_loss = total_loss + reg_loss

    return total_loss, residual_losses, data_loss


# ============================================================
# MAIN TRAINING LOOP
# ============================================================

def run_experiment(seed, W, degree, seeg_data, dt, T, N, embed_dim=16,
                    epochs=3000, batch_times_phys=64, batch_times_data=256,
                    lr_net=1e-4, lr_params=1e-3, lr_unc=1e-3, device="cpu", process_id=0):

    torch.manual_seed(seed)

    embed = nn.Embedding(N, embed_dim).to(device)
    net = StateNet(embed_dim=embed_dim, hidden=128, n_layers=4).to(device)
    params = PhysicalParameters(N, seed=seed).to(device)
    unc_weights = UncertaintyWeights().to(device)

    ic_tensor = torch.tensor(
        [[0.0, -5.0, 3.0, 0.0, 0.0]] * N, dtype=torch.float32, device=device
    )
    ic_tau = 1.0  # envelope timescale (seconds); IC dominates near t=0, network takes over after

    optimizer = torch.optim.Adam([
        {"params": list(net.parameters()) + list(embed.parameters()), "lr": lr_net},
        {"params": params.parameters(), "lr": lr_params},
        {"params": unc_weights.parameters(), "lr": lr_unc},
    ])

    best_loss = np.inf
    best_result = None

    epoch_bar = tqdm(total=epochs, desc=f"P{process_id} Exp{seed} [PINN]",
                      position=process_id, leave=True, dynamic_ncols=True)

    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss, residual_losses, data_loss = compute_losses(
            net, embed, params, unc_weights, W, degree, ic_tensor, ic_tau,
            seeg_data, dt, T, N, batch_times_phys, batch_times_data, device,
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(net.parameters()) + list(embed.parameters()) + list(params.parameters()), 5.0
        )
        optimizer.step()

        loss_val = total_loss.item()
        if loss_val < best_loss:
            best_loss = loss_val
            best_result = {
                "loss": best_loss,
                "data_loss": data_loss.item(),
                "coupling": params.coupling().item(),
                "Iext1": params.Iext1().item(),
                "Iext2": params.Iext2().item(),
                "tau0": params.tau0().item(),
                "tau2": params.tau2().item(),
                "x0": params.x0().detach().cpu().numpy().copy(),
            }

        epoch_bar.set_postfix({"loss": f"{loss_val:.4f}", "data": f"{data_loss.item():.4f}", "best": f"{best_loss:.4f}"})
        epoch_bar.update(1)

    epoch_bar.close()
    return best_result


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", nargs="?", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="Run self-check only, no training")
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--batch_times_phys", type=int, default=64)
    parser.add_argument("--batch_times_data", type=int, default=256)
    parser.add_argument("--lr_net", type=float, default=1e-4)
    parser.add_argument("--lr_params", type=float, default=1e-3)
    parser.add_argument("--n_cores", type=int, default=20)
    parser.add_argument("--total_runs", type=int, default=100)
    args = parser.parse_args()

    # ---- connectome ----
    weights = np.load(r"C:\Users\Arpit\PYTHON\Pipe_line_Project\weights_avg.npy").astype(np.float32)
    weights = weights / np.max(weights)
    W = torch.tensor(weights, dtype=torch.float32, device=device)
    degree = W.sum(dim=1)
    N = W.shape[0]
    print("Regions:", N)

    # ---- SEEG data ----
    store_every = 25
    edf_file = r"C:\Users\Arpit\PYTHON\Pipe_line_Project\avg_clean_seeg.edf"
    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)
    seeg_data_np = raw.get_data()[:, 0:60000]
    seeg_data_np = seeg_data_np[:, ::store_every].astype(np.float32)
    seeg_data_np = seeg_data_np - np.mean(seeg_data_np, axis=1, keepdims=True)
    seeg_data_np = seeg_data_np / (np.std(seeg_data_np, axis=1, keepdims=True) + 1e-8)
    seeg_data = torch.tensor(seeg_data_np, dtype=torch.float32, device=device)

    assert seeg_data.shape[0] == N
    T = seeg_data.shape[1]

    # FIX vs. File 2: dt derived from the real sampling rate, not hardcoded
    dt = store_every / raw.info["sfreq"]
    print(f"dt = {dt:.6f} s, T = {T} samples, T_max = {(T-1)*dt:.2f} s")

    if args.check:
        embed = nn.Embedding(N, 16).to(device)
        net = StateNet(embed_dim=16).to(device)
        ic_tensor = torch.tensor([[0.0, -5.0, 3.0, 0.0, 0.0]] * N, dtype=torch.float32, device=device)
        self_check(net, embed, ic_tensor, ic_tau=1.0, N=N, device=device)
        raise SystemExit(0)

    run_id = args.run_id
    experiments = list(range(run_id, args.total_runs, args.n_cores))

    region_names = [
        'lAMYG', 'lPHC', 'lTCPOL', 'lTCI', 'lHC', 'lPFCORB', 'lPFCPOL', 'lPFCDL',
        'lCCA', 'lCCR', 'lCCP', 'lPCS', 'lPCM', 'lIP', 'lPCI', 'lPCIP',
        'rPFCORB', 'rPFCPOL', 'rPFCDL', 'rPFCDM', 'rAMYG', 'rPHC', 'rTCPOL', 'rTCI',
        'rHC', 'rIP', 'rPCI', 'rPCIP', 'rPCS',
    ]

    results = np.zeros((len(experiments), 8 + N), dtype=np.float64)

    for i, exp_id in enumerate(experiments):
        result = run_experiment(
            seed=exp_id, W=W, degree=degree, seeg_data=seeg_data, dt=dt, T=T, N=N,
            epochs=args.epochs, batch_times_phys=args.batch_times_phys,
            batch_times_data=args.batch_times_data, lr_net=args.lr_net, lr_params=args.lr_params,
            device=device, process_id=run_id,
        )

        results[i, 0] = run_id
        results[i, 1] = exp_id
        results[i, 2] = result["loss"]
        results[i, 3] = result["coupling"]
        results[i, 4] = result["Iext1"]
        results[i, 5] = result["Iext2"]
        results[i, 6] = result["tau0"]
        results[i, 7] = result["tau2"]
        results[i, 8:] = result["x0"]

        print(f"\nExp {exp_id} done | loss={result['loss']:.6f} | data_loss={result['data_loss']:.6f}")

    header = ["ProcessID", "ExperimentID", "Loss", "GlobalCoupling", "Iext1", "Iext2", "tau0", "tau2"] + region_names
    save_file = f"optimization_results_pinn_process_{run_id}.txt"
    np.savetxt(save_file, results, fmt="%.8f", delimiter="\t", header="\t".join(header), comments="")
    print(f"\nSaved: {save_file}")