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
        print(f"Evaluating particle {idx + 1}/{len(x_list_set)} in serial mode.")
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


# Dominance check (maximize all objectives)
def dominates(y1, y2):
    return torch.all(y1 >= y2) and torch.any(y1 > y2)


# Fast non-dominated sort for NSGA-II (maximize all objectives)
def fast_non_dominated_sort(Y):
    n = Y.shape[0]
    S = [[] for _ in range(n)]
    n_dom = [0] * n
    rank = [0] * n
    fronts = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(Y[p], Y[q]):
                S[p].append(q)
            elif dominates(Y[q], Y[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    fronts.pop()
    return fronts, rank


# NSGA-II: rank + crowding based parent selection
def nsga2_environmental_selection(X, Y, pop_size):
    fronts, rank = fast_non_dominated_sort(Y)
    selected_indices = []
    crowding_map = {}

    for front in fronts:
        front_tensor = torch.tensor(front, dtype=torch.long, device=X.device)
        front_cd = crowding_distance(Y[front_tensor])
        for local_idx, idx in enumerate(front):
            crowding_map[idx] = front_cd[local_idx].item()

        if len(selected_indices) + len(front) <= pop_size:
            selected_indices.extend(front)
        else:
            remaining = pop_size - len(selected_indices)
            # Descend by crowding distance
            sorted_front = sorted(
                front, key=lambda idx: crowding_map[idx], reverse=True
            )
            selected_indices.extend(sorted_front[:remaining])
            break

    sel_tensor = torch.tensor(selected_indices, dtype=torch.long, device=X.device)
    return X[sel_tensor], Y[sel_tensor], rank, crowding_map


# Binary tournament selection (NSGA-II rule)
def binary_tournament(rank, crowding_map, i, j):
    if rank[i] < rank[j]:
        return i
    if rank[j] < rank[i]:
        return j
    if crowding_map.get(i, -float("inf")) > crowding_map.get(j, -float("inf")):
        return i
    if crowding_map.get(j, -float("inf")) > crowding_map.get(i, -float("inf")):
        return j
    return i if np.random.rand() < 0.5 else j


def tournament_select_indices(pop_size, rank, crowding_map):
    selected = []
    for _ in range(pop_size):
        i, j = np.random.randint(0, pop_size, size=2)
        selected.append(binary_tournament(rank, crowding_map, i, j))
    return selected


# Simulated Binary Crossover (SBX)
def sbx_crossover(p1, p2, bounds, eta_c=20.0, p_c=0.9):
    c1 = p1.clone()
    c2 = p2.clone()
    if np.random.rand() > p_c:
        return c1, c2

    for k in range(p1.shape[0]):
        u = np.random.rand()
        if u <= 0.5:
            beta = (2 * u) ** (1.0 / (eta_c + 1.0))
        else:
            beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0))
        c1[k] = 0.5 * ((1 + beta) * p1[k] + (1 - beta) * p2[k])
        c2[k] = 0.5 * ((1 - beta) * p1[k] + (1 + beta) * p2[k])

    c1 = torch.min(torch.max(c1, bounds[0]), bounds[1])
    c2 = torch.min(torch.max(c2, bounds[0]), bounds[1])
    return c1, c2


# Polynomial mutation
def polynomial_mutation(x, bounds, eta_m=20.0, p_m=None):
    y = x.clone()
    dim = y.shape[0]
    if p_m is None:
        p_m = 1.0 / dim

    for k in range(dim):
        if np.random.rand() > p_m:
            continue
        yl = bounds[0, k].item()
        yu = bounds[1, k].item()
        if yu - yl <= 0:
            continue

        val = y[k].item()
        delta1 = (val - yl) / (yu - yl)
        delta2 = (yu - val) / (yu - yl)
        u = np.random.rand()
        mut_pow = 1.0 / (eta_m + 1.0)

        if u < 0.5:
            xy = 1.0 - delta1
            v = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta_m + 1.0))
            deltaq = v ** mut_pow - 1.0
        else:
            xy = 1.0 - delta2
            v = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta_m + 1.0))
            deltaq = 1.0 - (v ** mut_pow)

        val = val + deltaq * (yu - yl)
        val = min(max(val, yl), yu)
        y[k] = val

    return y


def nsga2_make_offspring(X, bounds):
    pop_size = X.shape[0]
    Y = eval_problem_serial(X)
    fronts, rank = fast_non_dominated_sort(Y)

    crowding_map = {}
    for front in fronts:
        front_tensor = torch.tensor(front, dtype=torch.long, device=X.device)
        front_cd = crowding_distance(Y[front_tensor])
        for local_idx, idx in enumerate(front):
            crowding_map[idx] = front_cd[local_idx].item()

    parent_indices = tournament_select_indices(pop_size, rank, crowding_map)
    parents = X[torch.tensor(parent_indices, dtype=torch.long, device=X.device)]

    children = []
    for i in range(0, pop_size, 2):
        p1 = parents[i]
        p2 = parents[(i + 1) % pop_size]
        c1, c2 = sbx_crossover(p1, p2, bounds)
        c1 = polynomial_mutation(c1, bounds)
        c2 = polynomial_mutation(c2, bounds)
        children.append(c1)
        children.append(c2)

    offspring = torch.stack(children[:pop_size], dim=0)
    return offspring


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
current_seed = 1024  # Change this seed for independent verification runs
bounds = torch.tensor(bound, **tkwargs)

print(f"Initializing {n_particles} individuals using Scrambled Sobol Sequence with seed {current_seed}...")
X, _ = initialize_particles_sobol(n_particles, bounds, seed=current_seed)

print("Starting initial serial evaluations...")
Y = eval_problem_serial(X)

all_hv = []
initial_hv = compute_grouped_hv(Y)
all_hv.append(initial_hv)
print(f"Iter Initial: Grouped HV = {initial_hv:.4e}")

for t in range(max_iters):
    offspring = nsga2_make_offspring(X, bounds)
    Y_off = eval_problem_serial(offspring)

    X_combined = torch.cat([X, offspring], dim=0)
    Y_combined = torch.cat([Y, Y_off], dim=0)

    X, Y, _, _ = nsga2_environmental_selection(X_combined, Y_combined, n_particles)

    current_hv = compute_grouped_hv(Y)
    print(f"Iter {t + 1}: Grouped HV = {current_hv:.4e}")
    all_hv.append(current_hv)

# Save the final non-dominated solutions to CSV
final_mask = is_non_dominated(Y)
nd_X_final = X[final_mask].cpu().numpy()
nd_Y_final = Y[final_mask].cpu().numpy()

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
plt.title("NSGA-II Grouped Hypervolume over Iterations")
plt.grid(True)
plt.show()
