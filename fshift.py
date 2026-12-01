import math
import pandas as pd

CSV_PATH = r"/home/ieda/wangl/PY/vco/python/dual_ml/result_psocd.csv"
N_DESIGN_COLS = 11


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


def main():
    df = pd.read_csv(CSV_PATH, header=None)
    freq_values = [
        enforce_frequency_objective1(row.iloc[:N_DESIGN_COLS].tolist())
        for _, row in df.iterrows()
    ]
    df[N_DESIGN_COLS] = freq_values
    df.to_csv(CSV_PATH, header=False, index=False)
    print(f"Added fshift as last column in {CSV_PATH} ({len(freq_values)} rows).")


if __name__ == "__main__":
    main()
