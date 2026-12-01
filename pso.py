import math
import torch
import numpy as np
import pandas as pd
import os
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
from botorch.utils.multi_objective.pareto import is_non_dominated
import matplotlib.pyplot as plt
from torch.quasirandom import SobolEngine

# Replace this with your actual simulator import if available
from python.Allocate_EMX import Rect_Opt_Flow
from scipy.optimize import root_scalar

# Torch setting
tkwargs = {
    "dtype": torch.float64,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

# Bounds definition
bound_dict = {
    "Vd": [0.3, 1.1], "M0_FW": [0.01, 2.7],
    "M0_L": [30, 900], "M0_Mr": [1, 1],
    "M0_NF": [1, 100], "K": [0.005, 0.9],
    "VBAS": [0.3, 0.9], "C1": [100, 1000],
    "C2": [100, 1000], "L1": [10, 3000],
    "L2": [10, 3000]
}

bound = np.array([
    [bound_dict[key][0] for key in bound_dict],
    [bound_dict[key][1] for key in bound_dict]
])

def enforce_frequency_objective1(x):
    C1 = int(x[7])
    C2 = int(x[8])
    L1 = int(x[9])
    L2 = int(x[10])
    km = x[6]
    ration = (C2 * L2)/(C1 * L1)
    inner = math.sqrt(1 + ration ** 2 + ration * (4 * km ** 2 - 2))
    denom = 1 + ration - inner
    numer = 1 + ration + inner
    omiga = math.sqrt(numer / denom)
    fshift = (omiga - 3)/(2 * math.pi * 1e3)
    fshift = -math.fabs(fshift)
    return fshift

def _simulate_single(x_list):
    return Rect_Opt_Flow(x_list)

def _simulate_single_with_freq_objective(x):
    base_obj = _simulate_single(x)
    freq_obj = enforce_frequency_objective1(x)
    return base_obj + [freq_obj]

# Enforce pure serial evaluation
def eval_problem_serial(X: torch.Tensor) -> torch.Tensor:
    X_np = X.cpu().numpy()
    x_list_set = [x.tolist() for x in X_np]
    results = []
    for idx, x in enumerate(x_list_set):
        print(f"Evaluating particle {idx+1}/{len(x_list_set)} in serial mode.")
        base_obj = _simulate_single(x)
        freq_obj = enforce_frequency_objective1(x)
        results.append(base_obj + [freq_obj])
    return torch.tensor(results, dtype=torch.float64, device=X.device)

# Grouped HV computation without inner prints
def compute_grouped_hv(Y):
    sub_Y = Y
    ref_point = torch.tensor([0, 0, -10.0, -10], **tkwargs)
    part = DominatedPartitioning(ref_point=ref_point)
    part.update(sub_Y)
    total_hv = part.compute_hypervolume().item()
    return total_hv

# Crowding distance
def crowding_distance(Y):
    n, m = Y.shape
    dist = torch.zeros(n, dtype=Y.dtype, device=Y.device)
    for i in range(m):
        sorted_idx = torch.argsort(Y[:, i])
        dist[sorted_idx[0]] = float("inf")
        dist[sorted_idx[-1]] = float("inf")
        norm = Y[sorted_idx[-1], i] - Y[sorted_idx[0], i]
        if norm == 0:
            continue
        for j in range(1, n - 1):
            dist[sorted_idx[j]] += (
                (Y[sorted_idx[j + 1], i] - Y[sorted_idx[j - 1], i]) / norm
            )
    return dist

# Dominance check
def dominates(y1, y2):
    return torch.all(y1 >= y2) and torch.any(y1 > y2)

# Dual Global Best Selection
def select_dual_global_best(Y, X):
    mask = is_non_dominated(Y)
    nd_X = X[mask]
    nd_Y = Y[mask]

    # CD Leader Selection
    cd = crowding_distance(nd_Y)
    if torch.all(torch.isinf(cd)):
        best_cd_idx = torch.argmax(nd_Y[:, 0]).item()
    else:
        best_cd_idx = torch.argmax(cd).item()
    gbest_cd = nd_X[best_cd_idx]

    # HV Leader Selection
    full_hv = compute_grouped_hv(nd_Y)
    max_contrib = -float("inf")
    best_hv_idx = 0
    num_nd = nd_Y.shape[0]
    
    if num_nd > 1:
        for i in range(num_nd):
            subset = torch.cat([nd_Y[:i], nd_Y[i+1:]], dim=0)
            hv_sub = compute_grouped_hv(subset)
            contrib = full_hv - hv_sub
            if contrib > max_contrib:
                max_contrib = contrib
                best_hv_idx = i
    gbest_hv = nd_X[best_hv_idx]

    return gbest_cd, gbest_hv, mask, cd

# Dual Guide PSO update with dimension-wise alternating strategy and velocity limits
def dual_pso_update(X, V, P_best, gbest_cd, gbest_hv, current_iter, max_iters, bounds, w=0.4, c_cog=1.5, c_soc=1.5):
    prob_cd = math.cos((math.pi * current_iter) / (2 * max_iters)) ** 2
    r1 = torch.rand_like(X)
    r2 = torch.rand_like(X)
    
    leader_mask = torch.rand_like(X) < prob_cd
    
    gbest_composite = torch.where(
        leader_mask, 
        gbest_cd.unsqueeze(0).expand_as(X), 
        gbest_hv.unsqueeze(0).expand_as(X)
    )
    
    V_new = w * V + c_cog * r1 * (P_best - X) + c_soc * r2 * (gbest_composite - X)
    
    V_max = 0.2 * (bounds[1] - bounds[0])
    V_new = torch.clamp(V_new, -V_max, V_max)
    
    X_new = X + V_new
    return X_new, V_new

# Dual Guide Single optimization step
def Dual_Guide_MOPSO_step(X, V, P_best, P_best_Y, eval_fn, bounds, current_iter, max_iters):
    Y = eval_fn(X)
    for i in range(X.shape[0]):
        if dominates(Y[i], P_best_Y[i]):
            P_best[i] = X[i].clone()
            P_best_Y[i] = Y[i].clone()
            
    gbest_cd, gbest_hv, _, cd = select_dual_global_best(P_best_Y, P_best)
    
    X, V = dual_pso_update(X, V, P_best, gbest_cd, gbest_hv, current_iter, max_iters, bounds)
    
    X = torch.where(X < bounds[0], bounds[0] + 0.01 * (bounds[1] - bounds[0]), X)
    X = torch.where(X > bounds[1], bounds[1] - 0.01 * (bounds[1] - bounds[0]), X)
    
    return X, V, P_best, P_best_Y, cd, Y

# Sobol Initialization Function with specific Random Seed
def initialize_particles_sobol(n_particles, bounds, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    dim = bounds.shape[1]
    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    
    # Generate points in [0, 1] interval
    X_norm = sobol.draw(n_particles).to(**tkwargs)
    
    # Scale to the physical design constraints
    X = bounds[0] + (bounds[1] - bounds[0]) * X_norm
    V = torch.zeros_like(X)
    return X, V

# Main execution logic
n_particles = 40
max_iters = 40
current_seed = 1024 # Change this seed for independent verification runs
bounds = torch.tensor(bound, **tkwargs)

print(f"Initializing {n_particles} particles using Scrambled Sobol Sequence with seed {current_seed}...")
X, V = initialize_particles_sobol(n_particles, bounds, seed=current_seed)

P_best = X.clone()
print("Starting initial serial evaluations...")
P_best_Y = eval_problem_serial(P_best)

all_hv = []
initial_hv = compute_grouped_hv(P_best_Y)
all_hv.append(initial_hv)
print(f"Iter Initial: Grouped HV = {initial_hv:.4e}")

for t in range(max_iters):
    X, V, P_best, P_best_Y, cd, Y = Dual_Guide_MOPSO_step(
        X, V, P_best, P_best_Y, eval_problem_serial, bounds, t, max_iters
    )
    
    if t % 5 == 0:
        worst_idx = torch.argmin(cd)
        dim_to_mutate = torch.randint(X.shape[1], (1,))
        X[worst_idx, dim_to_mutate] = bounds[0, dim_to_mutate] + (
            bounds[1, dim_to_mutate] - bounds[0, dim_to_mutate]
        ) * torch.rand(1, **tkwargs)
        X[worst_idx] = torch.min(torch.max(X[worst_idx], bounds[0]), bounds[1])

    current_hv = compute_grouped_hv(P_best_Y)
    print(f"Iter {t+1}: Grouped HV = {current_hv:.4e}")
    all_hv.append(current_hv)

# Save the final non-dominated solutions to CSV
final_mask = is_non_dominated(P_best_Y)
nd_X_final = P_best[final_mask].cpu().numpy()
nd_Y_final = P_best_Y[final_mask].cpu().numpy()

combined_data = np.hstack((nd_X_final, nd_Y_final))
columns_x = list(bound_dict.keys())
columns_y = ["Obj1", "Obj2", "Obj3", "Obj4"]
output_df = pd.DataFrame(combined_data, columns=columns_x + columns_y)

output_path = os.path.join(os.getcwd(), f"nondpoint_seed{current_seed}.csv")
output_df.to_csv(output_path, index=False)
print(f"Optimization finished. Saved non-dominated solutions to: {output_path}")

# Plot
plt.figure()
plt.plot(all_hv)
plt.xlabel("Iteration")
plt.ylabel("Hypervolume")
plt.title("Dual-Guide MOPSO Grouped Hypervolume over Iterations")
plt.grid(True)
plt.show()
