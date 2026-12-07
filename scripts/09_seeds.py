"""Variabilidad entre semillas de entrenamiento (RF y LightGBM) y de la cartera LightGBM + LR.

Se reentrenan RF y LightGBM con los hiperparámetros elegidos en 04_train.py y cinco semillas
(0-4) y se evalúan en validación y en las 242 instancias de prueba. La regresión logística es
determinista (no depende de la semilla). Uso: python scripts/09_seeds.py --jobs 2
"""
import argparse, json, pickle
import numpy as np, pandas as pd, joblib
from joblib import Parallel, delayed
from _common import ROOT
from jsspc.instances import Instance
from jsspc.models import RFModel, LGBMModel, make_chooser
from jsspc.evaluate import eval_rule
import importlib
ev = importlib.import_module("05_evaluate")


def one(fam, seed, hp):
    tr, va = np.load(ROOT / "data/decisions_train.npz"), np.load(ROOT / "data/decisions_val.npz")
    if fam == "LGBM":
        m = LGBMModel(**hp, seed=seed).fit(tr["X"], tr["y"], va["X"], va["y"])
    else:
        m = RFModel(n_estimators=60, **hp, seed=seed).fit(tr["X"], tr["y"])
    refs = pickle.load(open(ROOT / "data/ref/ref_val.pkl", "rb"))
    val = [Instance(r["name"], r["machines"], r["times"], bks=r["ref_makespan"]) for r in refs]
    vg = float(eval_rule(val, lambda i: make_chooser(m), "v").gap_pct.mean())
    insts = [i for s in ev.load_sets().values() for i in s]
    df = eval_rule(insts, lambda i: make_chooser(m), fam)
    df["seed"] = seed; df["val_gap_pct"] = vg
    print(fam, seed, round(vg, 2), round(df.gap_pct.mean(), 2), flush=True)
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    tr = json.loads((ROOT / "results/training.json").read_text())
    tasks = [(f, s, tr[f"best_{f}"]["hp"]) for f in ("LGBM", "RF") for s in a.seeds]
    dfs = Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in tasks)
    df = pd.concat(dfs); df.to_csv(ROOT / "results/eval_seeds.csv", index=False)
    lr = pd.read_csv(ROOT / "results/eval_instances.csv").query("method == 'LR'").set_index("instance")
    summ = {}
    for fam in ("LGBM", "RF"):
        per = []
        for s in a.seeds:
            d = df[(df.method == fam) & (df.seed == s)].set_index("instance")
            port = np.minimum(d.makespan, lr.loc[d.index, "makespan"]) / d.bks * 100 - 100
            per.append(dict(seed=s, val=float(d.val_gap_pct.iloc[0]), ALL=float(d.gap_pct.mean()),
                            **{k: float(d[d.family == k].gap_pct.mean()) for k in ("ORLIB", "TA", "DMU")},
                            port_LR=float(port.mean())))
        p = pd.DataFrame(per)
        summ[fam] = {"per_seed": per, "mean": p.mean().to_dict(), "std": p.std(ddof=1).to_dict(),
                     "min": p.min().to_dict(), "max": p.max().to_dict()}
    (ROOT / "results/seeds.json").write_text(json.dumps(summ, indent=1))
    for fam in summ:
        print(fam, {k: (round(summ[fam]["mean"][k], 2), round(summ[fam]["std"][k], 2)) for k in summ[fam]["mean"]})


if __name__ == "__main__":
    main()
