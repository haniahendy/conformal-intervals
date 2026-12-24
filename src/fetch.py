"""Download the two regression datasets used in the benchmark.

Run: python3 src/fetch.py
"""
import hashlib
import pathlib
import urllib.request
import zipfile

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SOURCES = {
    "ccpp": ("https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip",
             "cc7b2a4977c0a44e", "CCPP/Folds5x2_pp.xlsx"),
    "enb2012": ("https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip",
                "499441eee27929a4", "ENB2012_data.xlsx"),
}


def main():
    DATA.mkdir(exist_ok=True)
    for name, (url, sha, member) in SOURCES.items():
        zip_path = DATA / f"{name}.zip"
        if not zip_path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, zip_path)
        digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        if not digest.startswith(sha):
            raise SystemExit(f"{name}: unexpected snapshot {digest[:16]} != {sha}")
        with zipfile.ZipFile(zip_path) as z:
            with z.open(member) as fh:
                df = pd.read_excel(fh)
        out = DATA / f"{name}.csv"
        df.to_csv(out, index=False)
        print(f"{name}: {df.shape[0]} rows x {df.shape[1]} columns -> {out.name} (zip sha256 {digest[:16]})")


if __name__ == "__main__":
    main()
