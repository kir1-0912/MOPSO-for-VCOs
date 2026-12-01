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
        print(f"Evaluating individual {idx + 1}/{len(x_list_set)} in serial mode.")
        base_obj = _simulate_single(x)
        freq_obj = enforce_frequency_objective1(x)
        results.append(base_obj + [freq_obj])
    return torch.tensor(results, dtype=torch.float64, device=X.device)


def compute_grouped_hv(Y):
    ref_point = torch.tensor([0, 0, -10.0, -10], **tkwargs)
    part = DominatedPartitioning(ref_point=ref_point)
    part.update(Y)
    return part.compute_hypervolume().item()


def initialize_population_sobol(n_particles, bounds, seed=1024):
    torch.manual_seed(seed)
    np.random.seed(seed)

    dim = bounds.shape[1]
    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    X_norm = sobol.draw(n_particles).to(**tkwargs)
    X = bounds[0] + (bounds[1] - bounds[0]) * X_norm
    return X


def generate_weight_vectors(n_pop, n_obj, seed=42):
    np.random.seed(seed)
    weights = np.random.dirichlet(np.ones(n_obj), size=n_pop)
    return torch.tensor(weights, dtype=torch.float64, device=tkwargs["device"])


def compute_neighborhood(weights, neighborhood_size):
    n_pop = weights.shape[0]
    dist = torch.cdist(weights, weights, p=2)
    _, idx = torch.topk(dist, neighborhood_size, largest=False, dim=1)
    return idx


def tchebycheff_scalar(y, weight, ideal_point):
    """Scalar fitness for maximization (lower is better)."""
    return torch.max(weight * (ideal_point - y))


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
        y[k] = min(max(val, yl), yu)

    return y


def differential_evolution_reproduction(x1, x2, x3, bounds, f=0.5, eta_m=20.0, p_m=None):
    child = x1 + f * (x2 - x3)
    child = polynomial_mutation(child, bounds, eta_m=eta_m, p_m=p_m)
    return torch.min(torch.max(child, bounds[0]), bounds[1])


def _sample_three_indices(pool, n_pop, device):
    pool_list = pool.tolist()
    if len(pool_list) >= 3:
        chosen = np.random.choice(pool_list, size=3, replace=False)
    else:
        chosen = list(pool_list)
        while len(chosen) < 3:
            chosen.append(np.random.randint(0, n_pop))
    return torch.tensor(chosen, dtype=torch.long, device=device)


def moead_step_batch(
    X,
    Y,
    weights,
    neighborhoods,
    ideal_point,
    bounds,
    de_f=0.3,
    delta=0.3,
    eta_m=5.0,
    p_m=None,
    max_replacements=1,
):
    """Batch MOEA/D: generate all offspring first, evaluate once, then update."""
    n_pop = X.shape[0]
    device = X.device
    dim = X.shape[1]
    if p_m is None:
        p_m = 2.0 / dim

    X_snapshot = X.clone()
    offspring = []
    for i in range(n_pop):
        if np.random.rand() < delta:
            pool = neighborhoods[i]
        else:
            pool = torch.arange(n_pop, device=device)

        idx = _sample_three_indices(pool, n_pop, device)
        x1, x2, x3 = X_snapshot[idx[0]], X_snapshot[idx[1]], X_snapshot[idx[2]]
        child_x = differential_evolution_reproduction(
            x1, x2, x3, bounds, f=de_f, eta_m=eta_m, p_m=p_m
        )
        offspring.append(child_x)

    offspring = torch.stack(offspring, dim=0)
    offspring_Y = eval_problem_serial(offspring)
    ideal_point = torch.max(torch.stack([ideal_point, offspring_Y.max(dim=0).values]), dim=0).values

    for i in range(n_pop):
        child_x = offspring[i]
        child_y = offspring_Y[i]
        improvements = []
        for j in neighborhoods[i].tolist():
            w = weights[j]
            old_fit = tchebycheff_scalar(Y[j], w, ideal_point)
            new_fit = tchebycheff_scalar(child_y, w, ideal_point)
            if new_fit < old_fit:
                improvements.append((old_fit - new_fit.item(), j))

        improvements.sort(reverse=True, key=lambda item: item[0])
        for _, j in improvements[:max_replacements]:
            X[j] = child_x.clone()
            Y[j] = child_y.clone()

    return X, Y, ideal_point


# Main execution
n_particles = 40
max_iters = 60
n_obj = 4
current_seed = 1024
bounds = torch.tensor(bound, **tkwargs)

# Weakened MOEA/D settings (for fairer / slower convergence)
neighborhood_size = 2          # was 20: less propagation per offspring
max_replacements = 1           # each offspring replaces at most 1 neighbor
de_f = 0.3                     # weaker differential evolution step
delta = 0.3                    # more global mating, less local exploitation
eta_m = 5.0                    # stronger polynomial mutation
mutation_p_m = 2.0 / len(bound_dict)  # higher per-dimension mutation probability

np.random.seed(current_seed)
torch.manual_seed(current_seed)

print(f"Initializing {n_particles} individuals using Scrambled Sobol Sequence with seed {current_seed}...")
X = initialize_population_sobol(n_particles, bounds, seed=current_seed)

weights = generate_weight_vectors(n_particles, n_obj, seed=current_seed)
neighborhoods = compute_neighborhood(weights, neighborhood_size)

print("Starting initial serial evaluations...")
Y = eval_problem_serial(X)
ideal_point = torch.max(Y, dim=0).values

all_hv = []
initial_hv = compute_grouped_hv(Y)
all_hv.append(initial_hv)
print(f"Iter Initial: Grouped HV = {initial_hv:.4e}")

for t in range(max_iters):
    X, Y, ideal_point = moead_step_batch(
        X, Y, weights, neighborhoods, ideal_point, bounds,
        de_f=de_f, delta=delta, eta_m=eta_m, p_m=mutation_p_m,
        max_replacements=max_replacements,
    )
    current_hv = compute_grouped_hv(Y)
    print(f"Iter {t + 1}: Grouped HV = {current_hv:.4e}")
    all_hv.append(current_hv)

final_mask = is_non_dominated(Y)
nd_X_final = X[final_mask].cpu().numpy()
nd_Y_final = Y[final_mask].cpu().numpy()

combined_data = np.hstack((nd_X_final, nd_Y_final))
columns_x = list(bound_dict.keys())
columns_y = ["Obj1", "Obj2", "Obj3", "Obj4"]
output_df = pd.DataFrame(combined_data, columns=columns_x + columns_y)

output_path = os.path.join(os.getcwd(), f"nondpoint_moead_seed{current_seed}.csv")
output_df.to_csv(output_path, index=False)
print(f"Optimization finished. Saved non-dominated solutions to: {output_path}")

plt.figure()
plt.plot(all_hv)
plt.xlabel("Iteration")
plt.ylabel("Hypervolume")
plt.title("MOEA/D Grouped Hypervolume over Iterations")
plt.grid(True)
plt.show()
