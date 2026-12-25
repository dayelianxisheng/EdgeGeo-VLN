"""Independent train/eval phases, with separate smoke weights and two paired references."""
from pathlib import Path
import json
import math
import os
import sys
import traceback
import fcntl

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.recovery_queue import now,atomic,run_phase
from scripts.recovery_report import read_metrics,check_traces,report
from scripts.deviation_report import audit_data,manifest
from edgegeo.experiments.results import read_json,summarize
from edgegeo.experiments.commands import make_plan
from edgegeo.experiments.catalog import resolve
from edgegeo.methods.recovery_screen import SCREENS


def check_run(path,train_ids,smoke):
    train,ev=path/"train",path/"eval"
    rows=[json.loads(x) for x in (train/"updates.jsonl").read_text().splitlines()]
    cfg=read_json(train/"plan.json")
    variant=cfg["variant"]
    mode=variant["method"]
    meta=read_json(train/"recovery.json")
    ids=[i for row in rows for i in row["episodes"]]
    if (len(rows)!=(1 if smoke else 300) or not set(ids)<=train_ids.keys()
            or meta["episodes"]!=rows[-1]["rollouts"] or meta["trainable_parameters"]<=0
            or any(t["update"]!=j or len(set(t["episodes"]))!=8 or not 0<t["grad_norm"]<math.inf
                   or t["peak_mib"]>40000 or not math.isfinite(t["loss"]) or t["supervised"]<1
                   for j,t in enumerate(rows,1))):
        raise RuntimeError("Invalid training signal, memory or budget")
    trial,agg=read_metrics(ev/"result")
    counters=read_json(ev/"recovery.json")
    logs=[json.loads(x) for x in (ev/"decisions.jsonl").read_text().splitlines()]
    eligible,events=check_traces(logs,trial,variant["threshold"])
    if (len(trial)!=(8 if smoke else 1839) or not eligible or
            counters["iterations"] or counters["trainable_parameters"] or
            len(events)!=counters["counts"].get("interventions",0) or
            any(t.get("screen")!=mode for t in logs) or
            any(abs(v-agg[k])>1e-5 for k,v in summarize(trial).items())):
        raise RuntimeError("Invalid evaluation trace")
    routes={train_ids[i] for i in ids}
    return dict(updates=len(rows),rollouts=meta["episodes"],unique=len(set(ids)),routes=len(routes),
                scenes=len({i[0] for i in routes}),parameters=meta["trainable_parameters"],
                supervised=sum(t["supervised"] for t in rows),counts=meta["counts"],eval=len(trial),
                eligible=len(eligible),triggered=len(events),peak_mib=max(t["peak_mib"] for t in rows))


def main():
    out=ROOT.parent
    lock=(out/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/"queue.json").exists():
        raise RuntimeError("Use a fresh snapshot")
    root=Path(os.environ["EDGEGEO_ETPNAV_ROOT"]).resolve()
    gt=root/"data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/val_unseen/val_unseen_bertidx.json.gz"
    train_ids={str(e["episode_id"]):(e["scene_id"],e["trajectory_id"]) for e in manifest(root,"train")}
    atomic(out/"dataset.json",audit_data(root))
    for ref in ("baseline","combined01"):
        data,agg=read_metrics(out/ref)
        if len(data)!=1839 or any(abs(x-agg[k])>1e-5 for k,x in summarize(data).items()):
            raise RuntimeError("Invalid reference "+ref)
    base=ROOT/"outputs/failure_recovery"
    plans=[]
    for name in SCREENS:
        d=base/name/"screen300"
        for phase in ("train","eval"):
            plan=make_plan(resolve("failure_recovery/"+name,phase),root,d/phase,
                           checkpoint=d/"train/recovery.step300.pt" if phase=="eval" else None)
            settings=plan["settings"]
            if (settings["envs"]!=8 or settings.get("iterations",300)!=300 or
                    settings.get("episodes",1839)!=1839 or settings.get("gradient_accumulation",1)!=1):
                raise RuntimeError("Protocol drift")
            plans.append(plan)
    atomic(out/"plans.json",plans)
    state=dict(started=now(),pid=os.getpid(),order=SCREENS,groups={n:"queued" for n in SCREENS},
               smoke={},results={},errors={})
    def update(name,phase):
        if name:
            state["groups"][name]=phase
        state.update(current=name,phase=phase,updated=now())
        atomic(out/"queue.json",state)
        print(now(),name,phase,flush=True)
    for smoke in [True,False]:
        rid="screen300_smoke" if smoke else "screen300"
        for name in SCREENS:
            if name in state["errors"]:
                continue
            d=base/name/rid
            try:
                for phase in ("train","eval"):
                    update(name,("smoke_" if smoke else "")+phase)
                    run_phase(name,phase,d,out/(name+"."+rid+"."+phase+".log"),rid,smoke=smoke,budget=300)
                audit=check_run(d,train_ids,smoke)
                if smoke:
                    state["smoke"][name]=audit
                    print(now(),name,"smoke verified",audit,flush=True)
                    update(name,"ready")
                    continue
                update(name,"audit")
                for ref in ("baseline","combined01"):
                    result=report(out/ref,d/"eval",gt)
                    atomic(out/(name+".vs_"+ref+".json"),result)
                    audit[ref]=dict(rescued=result["rescued"],regressed=result["regressed"],net=result["net"])
                audit.update(SR=100*result["current"]["success"],SPL=100*result["current"]["spl"])
                state["results"][name]=audit
                print(now(),name,audit,flush=True)
                update(name,"complete")
            except Exception as exc:
                state["errors"][name]=repr(exc)
                traceback.print_exc()
                update(name,"failed")
    update(None,"finished_with_errors" if state["errors"] else "complete")
    return int(bool(state["errors"]))


if __name__=="__main__":
    sys.exit(main())
