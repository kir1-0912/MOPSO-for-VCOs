import numpy as np
import pandas as pd

CSV_PATH = r"/home/ieda/wangl/PY/vco/gscouple/result_gscoupnsadd.csv"

# 1-based column index -> 0-based
COL_13 = 12
COL_14 = 13
COL_15 = 14
COL_16 = 15
COL_17 = 16


def is_non_dominated_max(Y: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated rows (maximize all objectives)."""
    n = Y.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if np.all(Y[j] >= Y[i]) and np.any(Y[j] > Y[i]):
                mask[i] = False
                break
    return mask


def main():
    df = pd.read_csv(CSV_PATH, header=None)

    col13 = df[COL_13].astype(float)
    col14 = df[COL_14].astype(float)
    col15 = df[COL_15].astype(float)

    obj16 = (-col13 - 145) * (col14 - 185)
    obj17 = -np.log(col15) / 2.0

    df[COL_16] = obj16
    df[COL_17] = obj17
    df.to_csv(CSV_PATH, header=False, index=False)
    print(f"Column 16 and 17 saved to source file: {CSV_PATH}")

    Y = np.column_stack([obj16.to_numpy(), obj17.to_numpy()])
    nd_mask = is_non_dominated_max(Y)
    nd_df = df[nd_mask]

    print(f"\nNon-dominated solutions (maximize col16, col17): {nd_mask.sum()}/{len(df)}")
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    print(nd_df.to_string(index=False, header=False))


if __name__ == "__main__":
    main()
