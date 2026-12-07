"""Comparativa de CP-SAT con distinto número de núcleos (hilos de búsqueda).

Resuelve las mismas instancias con CP-SAT y el mismo límite de tiempo variando solo
el número de hilos (por defecto 2, 4, 6 y 8). Cada instancia se resuelve de una en una,
para que CP-SAT disponga de todos los hilos pedidos sin competir con otros procesos.

Uso:
  python scripts/11_cores.py                       # 242 instancias, 2/4/6/8 hilos, 10 s (~2,5-3 h)
  python scripts/11_cores.py --workers 2 4 8       # otra lista de hilos
  python scripts/11_cores.py --subset 68           # solo el subconjunto de 68 instancias (~40 min)
  python scripts/11_cores.py --summary             # solo recalcula la tabla con lo ya ejecutado

Es reanudable: si se interrumpe, al relanzarlo salta las combinaciones ya resueltas.
Salidas: results/eval_cpsat_cores.csv (detalle) y results/cores.json (tabla resumen).
"""
import argparse, json, os, platform, time
import pandas as pd
from _common import ROOT
from jsspc.reference import solve_cpsat
import importlib

ev = importlib.import_module("05_evaluate")
OUT = ROOT / "results/eval_cpsat_cores.csv"


def subset68(insts):
    return [i for i in insts if i.name[:2] in ("ft", "ab", "or", "la") or i.name in [f"ta{k:02d}" for k in range(1, 11)]]


def size_class(nm):
    return "<=100" if nm <= 100 else "101-225" if nm <= 225 else "226-400" if nm <= 400 else "401-1000" if nm <= 1000 else ">1000"


def summarize():
    df = pd.read_csv(OUT)
    lg = pd.read_csv(ROOT / "results/eval_instances.csv")
    lg = lg[lg.method == "LGBM"].set_index("instance").makespan
    insts = sorted(df.instance.unique())
    # solo instancias resueltas con todas las configuraciones, para comparar lo mismo
    full = df.groupby("instance").workers.nunique()
    keep = full[full == df.workers.nunique()].index
    df = df[df.instance.isin(keep)].copy()
    df["cls"] = (df.n * df.m).map(size_class)
    base = df[df.workers == df.workers.min()].set_index("instance")
    rows = []
    for w, d in df.groupby("workers"):
        d = d.set_index("instance")
        r = dict(workers=int(w), n_inst=len(d),
                 gap_all=d.gap_pct.mean(),
                 gap_orlib=d[d.family == "ORLIB"].gap_pct.mean(),
                 gap_ta=d[d.family == "TA"].gap_pct.mean(),
                 gap_dmu=d[d.family == "DMU"].gap_pct.mean(),
                 gap_gt1000=d[d.cls == ">1000"].gap_pct.mean(),
                 pct_optimal=100 * d.optimal.mean(),
                 mean_seconds=d.seconds.mean(),
                 better_than_base=int((d.makespan < base.makespan.reindex(d.index)).sum()),
                 worse_than_base=int((d.makespan > base.makespan.reindex(d.index)).sum()),
                 lgbm_beats=int((lg.reindex(d.index) < d.makespan).sum()))
        rows.append(r)
    res = dict(rows=rows, cpu_count=os.cpu_count(), machine=platform.processor() or platform.machine(),
               system=platform.platform(), time_limit=float(df.time_limit.iloc[0]))
    json.dump(res, open(ROOT / "results/cores.json", "w"), indent=1)
    t = pd.DataFrame(rows).round(2)
    print(t.to_string(index=False))
    print(f"\nCPU lógicas: {os.cpu_count()}  |  {res['machine']}  |  {res['system']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--subset", type=int, choices=[68, 242], default=242)
    ap.add_argument("--limit", type=int, default=None, help="solo para pruebas: N instancias por conjunto")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summarize()
    ncpu = os.cpu_count() or 1
    if max(a.workers) > ncpu:
        print(f"AVISO: se piden {max(a.workers)} hilos y el equipo tiene {ncpu} CPU lógicas; "
              "los tiempos con más hilos que CPU no son representativos.")
    sets = ev.load_sets(a.limit)
    insts = [i for s in sets.values() for i in s]
    if a.subset == 68:
        insts = subset68(insts)
    done = set()
    rows = []
    if OUT.exists():
        old = pd.read_csv(OUT)
        rows = old.to_dict("records")
        done = {(r["instance"], int(r["workers"]), float(r["time_limit"])) for r in rows}
    total = len(insts) * len(a.workers)
    k = 0
    t0 = time.time()
    # bucle exterior por instancia: si se corta, todas las configuraciones avanzan a la vez
    for i in insts:
        for w in a.workers:
            k += 1
            if (i.name, w, a.time_limit) in done:
                continue
            cm, opt, secs, _ = solve_cpsat(i, a.time_limit, workers=w, seed=0)
            rows.append(dict(workers=w, time_limit=a.time_limit, instance=i.name, family=i.family,
                             n=i.n, m=i.m, makespan=cm, bks=i.bks, optimal=opt, seconds=secs,
                             gap_pct=100 * (cm / i.bks - 1)))
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"[{k}/{total}] {i.name:8s} w={w}  Cmax={cm:.0f}  gap={rows[-1]['gap_pct']:.2f}%  "
                  f"{secs:.1f}s  (transcurrido {(time.time() - t0) / 60:.0f} min)", flush=True)
    summarize()


if __name__ == "__main__":
    main()
