"""Turn both datasets into (X, y) frames with documented columns.

Run: python3 src/clean.py
"""
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CCPP_COLUMNS = {"AT": "temperature", "V": "exhaust_vacuum", "AP": "ambient_pressure", "RH": "relative_humidity",
                "PE": "power_output"}
ENB_COLUMNS = {"X1": "compactness", "X2": "surface_area", "X3": "wall_area", "X4": "roof_area", "X5": "height",
               "X6": "orientation", "X7": "glazing_area", "X8": "glazing_distribution", "Y1": "heating_load"}


def main():
    ccpp = pd.read_csv(DATA / "ccpp.csv").rename(columns=CCPP_COLUMNS)
    ccpp = ccpp[list(CCPP_COLUMNS.values())].dropna()
    ccpp.to_csv(DATA / "ccpp_clean.csv", index=False)

    enb = pd.read_csv(DATA / "enb2012.csv").rename(columns=ENB_COLUMNS)
    enb = enb[list(ENB_COLUMNS.values())].dropna()
    enb.to_csv(DATA / "enb2012_clean.csv", index=False)

    for name, df, target in (("ccpp", ccpp, "power_output"), ("enb2012", enb, "heating_load")):
        assert len(df) > 500, len(df)
        assert df.isna().sum().sum() == 0
        assert df[target].notna().all()
        print(f"{name}: {len(df):,} rows, target {target}, {df.shape[1] - 1} features")


if __name__ == "__main__":
    main()
