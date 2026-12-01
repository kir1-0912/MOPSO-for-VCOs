import math
import torch
import numpy as np
import pandas as pd
import os
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
from botorch.utils.multi_objective.pareto import is_non_dominated
import matplotlib.pyplot as plt
from torch.quasirandom import SobolEngine

from python.Allocate_EMX import Rect_Opt_Flow

tkwargs = {
    "dtype": torch.float64,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

bound_dict = {
    "Vd": [0.3, 1.1], "M0_FW": [0.01, 2.7],
    "M0_L": [30, 900], "M0_Mr": [1, 1],
    "M0_NF": [1, 100], "K": [0.005, 0.9],
    "VBAS": [0.3, 0.9], "C1": [100, 1000],
    "C2": [100, 1000], "L1": [10, 3000],
    "L2": [10, 3000],
}

bound = np.array([
    [bound_dict[key][0] for key in bound_dict],
    [bound_dict[key][1] for key in bound_dict],
])


def enforce_frequency_objective1(x):
    C1 = int(x[7])
    C2 = int(x[8])
    L1 = int(x[9])
    L2 = int(x[10])
    km = x[6]
    ration = (C2 * L2) / (C1 * L1)
    inner = math.sqrt(1 + ration ** 2 + ration * (4 * km ** 2 - 2))
    denom = 1 + ration - inner
    numer = 1 + ration + inner
    omiga = math.sqrt(numer / denom)
    fshift = (omiga - 3) / (2 * math.pi * 1e3)
    fshift = -math.fabs(fshift)
    return fshift


def _simulate_single(x_list):
    return Rect_Opt_Flow(x_list)


def eval_problem_serial(X: torch.Tensor) -> torch.Tensor:
    X_np = X.cpu().numpy()
    x_list_set = [x.tolist() for x in X_np]
    results = []
    for idx, x in enumerate(x_list_set):
        print(f"Evaluating particle {idx + 1}/{len(x_list_set)} in serial mode.")
        base_obj = _simulate_single(x)
        freq_obj = enforce_frequency_objective1(x)
        results.append(base_obj + [freq_obj])
    return torch.tensor(results, dtype=torch.float64, device=X.device)


def compute_grouped_hv(Y):
    ref_point = torch.tensor([0, 0, -10.0, -10], **tkwargs)
    part = DominatedPartitioning(ref_point=ref_point)
    part.update(Y)
    return part.compute_hypervolume().item()


def crowding_distance(Y):
    n, m = Y.shape
    if n == 0:
        return torch.empty(0, dtype=Y.dtype, device=Y.device)
    if n == 1:
        return torch.tensor([float("inf")], dtype=Y.dtype, device=Y.device)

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


def dominates(y1, y2):
    return torch.all(y1 >= y2) and torch.any(y1 > y2)


def select_gbest_by_crowding_distance(Y, X):
    """Select global best from non-dominated set by maximum crowding distance."""
    mask = is_non_dominated(Y)
    nd_X = X[mask]
    nd_Y = Y[mask]

    if nd_X.shape[0] == 0:
        return X[0]

    cd = crowding_distance(nd_Y)
    if torch.all(torch.isinf(cd)):
        best_idx = torch.argmax(nd_Y[:, 0]).item()
    else:
        best_idx = torch.argmax(cd).item()
    return nd_X[best_idx]


def pso_update(X, V, P_best, gbest, bounds, w=0.4, c_cog=1.5, c_soc=1.5):
    r1 = torch.rand_like(X)
    r2 = torch.rand_like(X)
    V_new = w * V + c_cog * r1 * (P_best - X) + c_soc * r2 * (gbest.unsqueeze(0) - X)

    V_max = 0.2 * (bounds[1] - bounds[0])
    V_new = torch.clamp(V_new, -V_max, V_max)

    X_new = X + V_new
    X_new = torch.where(X_new < bounds[0], bounds[0] + 0.01 * (bounds[1] - bounds[0]), X_new)
    X_new = torch.where(X_new > bounds[1], bounds[1] - 0.01 * (bounds[1] - bounds[0]), X_new)
    return X_new, V_new


def mopso_step(X, V, P_best, P_best_Y, bounds, w=0.4, c_cog=1.5, c_soc=1.5):
    Y = eval_problem_serial(X)

    for i in range(X.shape[0]):
        if dominates(Y[i], P_best_Y[i]):
            P_best[i] = X[i].clone()
            P_best_Y[i] = Y[i].clone()

    gbest = select_gbest_by_crowding_distance(P_best_Y, P_best)
    X, V = pso_update(X, V, P_best, gbest, bounds, w=w, c_cog=c_cog, c_soc=c_soc)
    return X, V, P_best, P_best_Y, Y


def initialize_particles_sobol(n_particles, bounds, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    dim = bounds.shape[1]
    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    X_norm = sobol.draw(n_particles).to(**tkwargs)
    X = bounds[0] + (bounds[1] - bounds[0]) * X_norm
    V = torch.zeros_like(X)
    return X, V


# Main execution
n_particles = 40
max_iters = 40
current_seed = 1024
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
    X, V, P_best, P_best_Y, _ = mopso_step(X, V, P_best, P_best_Y, bounds)
    current_hv = compute_grouped_hv(P_best_Y)
    print(f"Iter {t + 1}: Grouped HV = {current_hv:.4e}")
    all_hv.append(current_hv)

final_mask = is_non_dominated(P_best_Y)
nd_X_final = P_best[final_mask].cpu().numpy()
nd_Y_final = P_best_Y[final_mask].cpu().numpy()

combined_data = np.hstack((nd_X_final, nd_Y_final))
columns_x = list(bound_dict.keys())
columns_y = ["Obj1", "Obj2", "Obj3", "Obj4"]
output_df = pd.DataFrame(combined_data, columns=columns_x + columns_y)

output_path = os.path.join(os.getcwd(), f"nondpoint_psocd_seed{current_seed}.csv")
output_df.to_csv(output_path, index=False)
print(f"Optimization finished. Saved non-dominated solutions to: {output_path}")

plt.figure()
plt.plot(all_hv)
plt.xlabel("Iteration")
plt.ylabel("Hypervolume")
plt.title("MOPSO (CD gbest) Grouped Hypervolume over Iterations")
plt.grid(True)
plt.show()
