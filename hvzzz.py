import numpy as np
import pandas as pd

CSV_PATH = r"/home/ieda/wangl/PY/vco/python/dual_ml/result/result_moead.csv"
BATCH_SIZE = 40

COL_13 = 12
COL_14 = 13
COL_15 = 14


def compute_metric(col13, col14, col15):
    term1 = -col13 / 10
    term2 = col14 / 10
    term3 = -col15
    return term1 * term2 * (term3 + 10)


def main():
    df = pd.read_csv(CSV_PATH, header=None)

    col13 = df[COL_13].astype(float)
    col14 = df[COL_14].astype(float)
    col15 = df[COL_15].astype(float)

    metric = compute_metric(col13, col14, col15)
    n_rows = len(metric)
    n_batches = (n_rows + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(n_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, n_rows)
        batch_values = metric.iloc[start:end]
        print(batch_values.max())


if __name__ == "__main__":
    main()
