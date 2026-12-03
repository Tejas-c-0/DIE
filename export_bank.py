"""Export a measured seed-101 source bank and verify target forecasts against disk."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from forecast import forecast
from pilot import descriptor, FAMILIES, RATES
from train_timed import load, METHODS


def export(run, output):
    datasets=load()
    conditions=[dict(family=f,rate=r) for f in FAMILIES for r in RATES]
    bank=dict(seed=101,units="balanced accuracy percentage points",conditions=conditions,sources=[])
    split={i:train_test_split(x,y,test_size=.3,random_state=101,stratify=y)[0]
           for i,(_,x,y) in datasets.items()}
    models=("logistic","forest")
    files={m:pd.read_csv(run/f"101-{m}"/"source_profiles.csv").set_index(["id","family","rate"])
           for m in models}
    for i,(role,_,_) in datasets.items():
        if role!="source":
            continue
        record=dict(id=i,signature=descriptor(split[i]).tolist(),profiles={})
        for model in models:
            record["profiles"][model]=[float(files[model].loc[(i,c["family"],c["rate"]),"drop"]) for c in conditions]
        bank["sources"].append(record)
    for model in models:
        observed=pd.read_csv(run/f"101-{model}"/"forecasts.csv").set_index(["id","family","rate"])
        for i,(role,_,_) in datasets.items():
            if role=="target":
                pred=forecast(split[i],bank,model).set_index(["family","rate"])
                recorded=observed.loc[i].reindex(pred.index)
                np.testing.assert_allclose(pred[list(METHODS)],recorded[list(METHODS)],atol=1e-9)
                assert np.array_equal(pred.donor,recorded.donor)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(bank,indent=2))
    print("Both model banks reproduced every first-seed target forecast.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        export(args.run,args.output)
