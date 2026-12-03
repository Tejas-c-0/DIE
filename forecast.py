"""Use a saved source bank to forecast nine expected accuracy drops for a new table."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pilot import descriptor

ROOT = Path(__file__).resolve().parent


def forecast(x, bank, model):
    x = np.asarray(x, dtype=float)
    if x.ndim!=2 or len(x)<3 or not np.isfinite(x).all() or (x.std(axis=0)>0).sum()<2:
        raise ValueError("Supply at least three complete numeric rows and two nonconstant feature columns.")
    signatures=np.asarray([r["signature"] for r in bank["sources"]])
    profiles=np.asarray([r["profiles"][model] for r in bank["sources"]])
    scale=signatures.std(axis=0)
    distances=np.linalg.norm((signatures-descriptor(x))/np.where(scale>0,scale,1),axis=1)
    nearest=int(distances.argmin())
    return pd.DataFrame(bank["conditions"]).assign(
        pooled=profiles.mean(axis=0),
        weighted=np.average(profiles,axis=0,weights=1/np.maximum(distances,1e-12)),
        nearest=profiles[nearest],
        donor=bank["sources"][nearest]["id"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features",type=Path,help="CSV with a header, numeric training features only. Omit target labels and IDs.")
    parser.add_argument("--model",choices=("logistic","forest"),default="logistic")
    parser.add_argument("--bank",type=Path,default=ROOT/"replication"/"source_bank.json")
    args=parser.parse_args()
    table=forecast(pd.read_csv(args.features).to_numpy(),json.loads(args.bank.read_text()),args.model)
    print(table.to_csv(index=False),end="")
