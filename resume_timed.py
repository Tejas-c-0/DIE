"""Resume this timed experiment from its last completed model block."""
import argparse
import json
import tempfile
import time
from pathlib import Path

from threadpoolctl import threadpool_limits
from train_timed import block, load, timestamp


def resume(run):
    progress=run/"progress.json"
    state=json.loads(progress.read_text())
    if "completed_utc" in state:
        return
    data=load()
    start=time.monotonic()
    completed=state["blocks"]
    previous=completed[-1]["elapsed_s"] if completed else 0.0
    state.setdefault("resumptions",[]).append(dict(resumed_utc=timestamp(),
        prior_completed_s=previous, previous_block=completed[-1]["name"] if completed else None))
    def save():
        tmp=progress.with_suffix(".tmp")
        tmp.write_text(json.dumps(state,indent=2))
        tmp.replace(progress)
    save()
    while previous+time.monotonic()-start < state["seconds_requested"] or len(completed)%2:
        index=len(completed)
        seed=101+index//2
        model=("logistic","forest")[index%2]
        name=f"{seed}-{model}"
        with tempfile.TemporaryDirectory(dir=run) as scratch:
            folder=Path(scratch)/name
            fits,n=block(data,folder,seed,model)
            dest=run/name
            dest.mkdir(exist_ok=True)
            for result in folder.glob("*.csv"):
                result.replace(dest/result.name)
        completed.append(dict(name=name,fits=fits,target_measurements=n,finished_utc=timestamp(),
                              elapsed_s=round(previous+time.monotonic()-start,3)))
        save()
    state.update(completed_utc=timestamp(),elapsed_s=round(previous+time.monotonic()-start,3))
    save()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        resume(args.run)
