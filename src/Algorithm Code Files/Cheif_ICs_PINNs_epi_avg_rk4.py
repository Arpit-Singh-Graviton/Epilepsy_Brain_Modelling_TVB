# ============================================================
# PATIENT-SPECIFIC EPILEPTOR INVERSION
#
# FIT:
#     x0 (regional excitability)
#     global_coupling
#     Iext
#     tau0
#
# DATA:
#     weights.npy          (29 x 29)
#     filtered_data.npy    (29 x T)
#
# EMPIRICAL DATA IS ALREADY REGION-LEVEL
# SO NO GAIN MATRIX IS NEEDED
# ============================================================
# 5D epileptor, RK4
#

import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")
#device = torch.device("cuda" if torch.cuda.is_available()else "cpu")

print("Device:", device)

import mne
import numpy as np

# ============================================================
# LOAD CONNECTOME
# ============================================================
weights = np.load(r"C:\Users\Arpit\PYTHON\Pipe_line_Project\weights_avg.npy").astype(np.float32)

weights = weights / np.max(weights)

W = torch.tensor(weights,dtype=torch.float32,device=device)

N = W.shape[0]

print("Regions:", N)

# ============================================================
# PARAMETER PREDICTION NETWORK
#
# INPUT:
#     (Batch, Regions, Time)
#
# OUTPUT:
#     29 x0 values
#     1 Global Coupling
#     1 tau0
#     1 tau2
#     1 Iext1
#     1 Iext2
#
# Total outputs = N + 5
# ============================================================

class ParameterNet(nn.Module):

    def __init__(self, N):

        super(ParameterNet, self).__init__()

        self.features = nn.Sequential(

            nn.Conv1d(
                in_channels=N,
                out_channels=64,
                kernel_size=7,
                padding=3
            ),

            nn.ReLU(),

            nn.Conv1d(
                64,
                128,
                kernel_size=7,
                padding=3
            ),

            nn.ReLU(),

            nn.Conv1d(
                128,
                256,
                kernel_size=7,
                padding=3
            ),

            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)

        )

        self.regressor = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256,128),

            nn.ReLU(),

            nn.Linear(128,64),

            nn.ReLU(),

            nn.Linear(64,N+5)

        )

    def forward(self, x):

        x = self.features(x)

        x = self.regressor(x)

        return x

# ============================================================
# PARAMETER NETWORK
# ============================================================

network = ParameterNet(N).to(device)

print(network)

# ============================================================
# LOAD EMPIRICAL DATA
#
# SHAPE:
# (29,T)
# ============================================================

store_every = 25

edf_file = r"C:\Users\Arpit\PYTHON\Pipe_line_Project\avg_clean_seeg.edf"

raw = mne.io.read_raw_edf(edf_file,preload=True,verbose=False)

# ------------------------------------------------------------
# EXTRACT SIGNAL MATRIX
# ------------------------------------------------------------
# Shape:
# (CHANNELS, TIME)
# ------------------------------------------------------------

seeg_data_np = raw.get_data()

print(seeg_data_np.shape)

seeg_data_np = seeg_data_np[:,0:60000]

print(seeg_data_np.shape)

#store_every use here save in seeg_data_np
seeg_data_np = seeg_data_np[:, ::store_every]

seeg_data_np = seeg_data_np.astype(np.float32)

print("EDF shape:", seeg_data_np.shape)

# ------------------------------------------------------------
# Z-SCORE EACH REGION
# ------------------------------------------------------------

seeg_data_np = (seeg_data_np- np.mean(seeg_data_np,axis=1,keepdims=True))

seeg_data_np = (seeg_data_np/ (np.std(seeg_data_np,axis=1,keepdims=True)+ 1e-8))

seeg_data = torch.tensor(seeg_data_np,dtype=torch.float32,device=device)

assert seeg_data.shape[0] == N

T = seeg_data.shape[1]

print("Timepoints:", T)

# ============================================================
# SIMULATION SETTINGS
# ============================================================

dt = store_every / raw.info["sfreq"]

simulation_steps = T

# ============================================================
# FIXED INITIAL CONDITIONS
#
# IMPORTANT:
# SAME INITIAL STATE EVERY EPOCH
# ============================================================

torch.manual_seed(42)
###########################################
###########################################
x1_init = torch.zeros(N, device=device) #-2.0 + 0.01 * torch.randn(N, device=device)x = torch.zeros(10)
y1_init = -5*torch.ones(N, device=device) #-20.0 + 0.10 * torch.randn(N, device=device)
z_init  = 3*torch.ones(N, device=device) #2.0 + 0.05 * torch.randn(N, device=device)
x2_init = torch.zeros(N, device=device) #-2.0 + 0.01 * torch.randn(N, device=device)
y2_init = torch.zeros(N, device=device) #0.00 + 0.01 * torch.randn(N, device=device)
# x1_init = -2.0 + 0.01 * torch.randn(N, device=device)
# y1_init = -20.0 + 0.10 * torch.randn(N, device=device)
# z_init  =  2.0 + 0.05 * torch.randn(N, device=device)
# x2_init = -2.0 + 0.01 * torch.randn(N, device=device)
# y2_init =  0.00 + 0.01 * torch.randn(N, device=device)
#############################################
#############################################

print(x1_init)
print(y1_init)
print(z_init)
print(x2_init)
print(y2_init)

def epileptor_rhs(x1,y1,z,x2,y2,W,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks=0.0,):
    # ----------------------------------------------------
    # TVB-LIKE DIFFUSIVE COUPLING
    #
    # sum_j W_ij (x_j - x_i)
    # ----------------------------------------------------

    coupling_input = (torch.matmul(W, x1)-torch.sum(W,dim=1) * x1)

    coupling_input = (global_coupling* coupling_input)

    # ----------------------------------------
    # f1(x1,x2)
    # ----------------------------------------

    f1 = torch.where(x1 < 0,x1**3 - 3*x1**2,(x2 - 0.6*(z-4.0)**2)*x1)

    # ----------------------------------------
    # f2(x2)
    # ----------------------------------------

    f2 = torch.where(x2 < -0.25,torch.zeros_like(x2),6*(x2 + 0.25))

    # ----------------------------------------
    # ODEs
    # ----------------------------------------

    dx1 = (y1- f1- z+ Iext1+ coupling_input)

    dy1 = (1- 5*x1**2- y1)

    dz = (4*(x1 - x0)- z- Ks*coupling_input) / tau0

    g = 0.1 * x1

    dx2 = (-y2+ x2- x2**3+ Iext2+ 2*g- 0.3*(z - 3.5))

    dy2 = (-y2 + f2) / tau2   
    
    return dx1, dy1, dz, dx2, dy2

# ============================================================
# EPILEPTOR-LIKE MODEL
# ============================================================

def simulate(simulation_steps,W,dt,N,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks=0.0,):

    # --------------------------------------------------------
    # SAME INITIAL CONDITIONS
    # --------------------------------------------------------

    x1 = x1_init.clone()
    y1 = y1_init.clone()
    z  = z_init.clone()
    x2 = x2_init.clone()
    y2 = y2_init.clone()

    x1_hist = []

    # --------------------------------------------------------
    # TIME LOOP
    # --------------------------------------------------------

    for t in range(simulation_steps):

        k1 = epileptor_rhs(x1, y1, z, x2, y2,W,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks,)
    
        k2 = epileptor_rhs(
                            x1 + 0.5*dt*k1[0],
                            y1 + 0.5*dt*k1[1],
                            z  + 0.5*dt*k1[2],
                            x2 + 0.5*dt*k1[3],
                            y2 + 0.5*dt*k1[4], W,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks,)
        
        k3 = epileptor_rhs(
                            x1 + 0.5*dt*k2[0],
                            y1 + 0.5*dt*k2[1],
                            z  + 0.5*dt*k2[2],
                            x2 + 0.5*dt*k2[3],
                            y2 + 0.5*dt*k2[4],W,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks,)
        
        k4 = epileptor_rhs(
                            x1 + dt*k3[0],
                            y1 + dt*k3[1],
                            z  + dt*k3[2],
                            x2 + dt*k3[3],
                            y2 + dt*k3[4],W,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks,)

        # RK4 update
        x1 = x1 + dt/6 * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        
        y1 = y1 + dt/6 * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        
        z = z + dt/6 * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        
        x2 = x2 + dt/6 * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        
        y2 = y2 + dt/6 * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4])
        
        # Save state after integration
        x1_hist.append(x1)

    x1_hist = torch.stack(x1_hist)

    # (T,N) -> (N,T)

    return x1_hist.T

# ============================================================
# SINGLE EXPERIMENT
# ============================================================
def run_experiment(seed, process_id=0, position=None):

    torch.manual_seed(seed)

    # --------------------------------------------------------
    # PARAMETERS TO FIT
    # --------------------------------------------------------

    # x0 = nn.Parameter(-2.5+ 0.3 * torch.randn(N,device=device))# verified

    # global_coupling = nn.Parameter(torch.empty((), device=device).uniform_(0.2, 0.8))
    
    # Iext1 = nn.Parameter(3.0 + 0.05 * torch.randn((), device=device))

    # Iext2 = nn.Parameter(0.45 + 0.05 * torch.randn((), device=device))

    # tau0 = nn.Parameter(2857 * (1.2 + 0.5 * torch.randn((), device=device)))

    # tau2 = nn.Parameter(10 * (1 + 0.01 * torch.randn((), device=device)))

    #optimizer = torch.optim.Adam([x0,global_coupling,Iext1,Iext2,tau0,tau2],lr=0.005)
    optimizer = torch.optim.Adam(network.parameters(),lr=1e-4)
    
    ###########################################################
    ###########################################################
    ###########################################################
    epochs = 250
    ###########################################################
    ###########################################################
    ###########################################################
    
    best_loss = np.inf

    best_result = None


    ######
    # EPOCH PROGRESS BAR
    ######

    epoch_bar = tqdm(total=epochs, desc=f"P{process_id} Exp{seed}", position=process_id, leave=True, dynamic_ncols=True)

    # ========================================================
    # TRAIN
    # ========================================================

    for epoch in range(epochs):

        #optimizer.zero_grad()

        optimizer.zero_grad()


        ###########################################################
        # NETWORK PREDICTION
        ###########################################################
        
        input_signal = seeg_data.unsqueeze(0)
        
        pred = network(input_signal)
        
        pred = pred.squeeze(0)

        ###########################################################
        # Convert network outputs
        ###########################################################
        
        x0_raw = pred[:N]
        
        coupling_raw = pred[N]
        
        tau0_raw = pred[N+1]
        
        tau2_raw = pred[N+2]
        
        Iext1_raw = pred[N+3]
        
        Iext2_raw = pred[N+4]
        
        ###########################################################
        # Biological mapping
        ###########################################################
        
        x0 = -4.0 + 3.8 * torch.sigmoid(x0_raw)
        
        global_coupling = 0.05 + 3.45 * torch.sigmoid(coupling_raw)
        
        tau0 = 1000.0 + 4000.0 * torch.sigmoid(tau0_raw)
        
        tau2 = 5.0 + 15.0 * torch.sigmoid(tau2_raw)
        
        Iext1 = 2.5 + 1.5 * torch.sigmoid(Iext1_raw)
        
        Iext2 = torch.sigmoid(Iext2_raw)

        
        node_activity = simulate(simulation_steps,W,dt,N,global_coupling,tau0,tau2,Iext1,Iext2,x0,Ks=0.0)

        # ----------------------------------------------------
        # NORMALIZE MODEL SIGNALS
        # ----------------------------------------------------

        model = (node_activity-torch.mean(node_activity,dim=1,keepdim=True))

        model = (model/(torch.std(model,dim=1,keepdim=True)+ 1e-8))

        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        mse_loss = torch.mean((model - seeg_data)**2)

        corr_loss = (1.0-torch.mean(model * seeg_data))

        reg_loss = (0.0001*torch.mean(x0**2))

        tau_reg = 1e-5 * (tau0 - 2857.0) ** 2

        loss = (0.45*mse_loss+0.45*corr_loss+reg_loss + 0.1*tau_reg)

        loss.backward()

        optimizer.step()

        # ----------------------------------------------------
        # BIOLOGICAL CONSTRAINTS
        # ----------------------------------------------------

        with torch.no_grad():

            ###########################################################
            # x0
            ###########################################################
            
            x0 = -4.0 + 3.8*torch.sigmoid(x0_raw)
            
            ###########################################################
            # coupling
            ###########################################################
            
            global_coupling = 0.05 + 3.45*torch.sigmoid(coupling_raw)
            
            ###########################################################
            # tau0
            ###########################################################
            
            tau0 = 1000.0 + 4000.0*torch.sigmoid(tau0_raw)
            
            ###########################################################
            # tau2
            ###########################################################
            
            tau2 = 5.0 + 15.0*torch.sigmoid(tau2_raw)
            
            ###########################################################
            # Iext1
            ###########################################################
            
            Iext1 = 2.5 + 1.5*torch.sigmoid(Iext1_raw)
            
            ###########################################################
            # Iext2
            ###########################################################
            
            Iext2 = torch.sigmoid(Iext2_raw)

        # ----------------------------------------------------
        # SAVE BEST
        # ----------------------------------------------------
        
        if loss.item() < best_loss:

            best_loss = loss.item()

            best_result = {

                "loss": best_loss,

                "coupling":global_coupling.item(),

                "Iext1":Iext1.item(),

                "Iext2":Iext2.item(),

                "tau0":tau0.item(),

                "tau2":tau2.item(),

                "x0":x0.detach().cpu().numpy().copy()
            }

        # ----------------------------------------------------
        # UPDATE PROGRESS BAR
        # ----------------------------------------------------

        epoch_bar.set_postfix({
            "epoch": epoch + 1,
            "loss": f"{loss.item():.5f}",
            "best": f"{best_loss:.5f}"
        })

        epoch_bar.update(1)

    epoch_bar.close()

    return best_result

  
# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    try:
        run_id = int(sys.argv[1])
    except:
        run_id = 0

    n_cores = 20
    total_runs = 100

    experiments = list(range(run_id, total_runs, n_cores))

    # --------------------------------------------------------
    # Brain region names (must match the order of x0)
    # --------------------------------------------------------
    region_names = [
        'lAMYG',
        'lPHC',
        'lTCPOL',
        'lTCI',
        'lHC',
        'lPFCORB',
        'lPFCPOL',
        'lPFCDL',
        'lCCA',
        'lCCR',
        'lCCP',
        'lPCS',
        'lPCM',
        'lIP',
        'lPCI',
        'lPCIP',
        'rPFCORB',
        'rPFCPOL',
        'rPFCDL',
        'rPFCDM',
        'rAMYG',
        'rPHC',
        'rTCPOL',
        'rTCI',
        'rHC',
        'rIP',
        'rPCI',
        'rPCIP',
        'rPCS'
    ]

    # --------------------------------------------------------
    # Results matrix
    # 8 scalar parameters + N x0 values
    # --------------------------------------------------------
    results = np.zeros((len(experiments), 8 + N), dtype=np.float64)

    # --------------------------------------------------------
    # Run experiments
    # --------------------------------------------------------
    for i, exp_id in enumerate(experiments):

        result = run_experiment(seed=exp_id,process_id=run_id)

        # Store results
        results[i, 0] = run_id
        results[i, 1] = exp_id
        results[i, 2] = result["loss"]
        results[i, 3] = result["coupling"]
        results[i, 4] = result["Iext1"]
        results[i, 5] = result["Iext2"]
        results[i, 6] = result["tau0"]
        results[i, 7] = result["tau2"]
        results[i, 8:] = result["x0"]

        # Display progress
        print("\n" + "=" * 60)
        print(f"Process     : {run_id}")
        print(f"Experiment  : {exp_id}")
        print(f"Loss        : {result['loss']:.8f}")
        print(f"Coupling    : {result['coupling']:.8f}")
        print(f"Iext1       : {result['Iext1']:.8f}")
        print(f"Iext2       : {result['Iext2']:.8f}")
        print(f"tau0        : {result['tau0']:.8f}")
        print(f"tau2        : {result['tau2']:.8f}")
        print("=" * 60)

    # --------------------------------------------------------
    # Create column header
    # --------------------------------------------------------
    header = [
        "ProcessID",
        "ExperimentID",
        "Loss",
        "GlobalCoupling",
        "Iext1",
        "Iext2",
        "tau0",
        "tau2",
    ] + region_names

    header_text = "\t".join(header)

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------
    save_file = f"optimization_results_process_{run_id}.txt"

    np.savetxt(
        save_file,
        results,
        fmt="%.8f",
        delimiter="\t",
        header=header_text,
        comments=""      # removes the default '#'
    )

    print("\nResults successfully saved!")
    print(f"Output file : {save_file}")
    print(f"Matrix shape: {results.shape}")