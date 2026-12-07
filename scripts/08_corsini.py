"""Evaluación del modelo preentrenado de Corsini et al. (2024) (Self-Labeling Pointer Network, SPN).

Requiere un entorno aparte con PyTorch y PyTorch Geometric y una copia del repositorio original:
    git clone https://github.com/AndreaCorsini1/SelfLabelingJobShop  ../SelfLabelingJobShop
Uso (desde la raíz de JSSP-TFM, con el entorno .venv-gnn activado):
    python scripts/08_corsini.py --repo ../SelfLabelingJobShop --beta 1 128 --threads 2

Para cada una de las 242 instancias de prueba se ejecuta:
  - beta = 1   : decodificación voraz (un solo plan, comparable a una regla de despacho)
  - beta = 128 : muestreo de 128 planes y se conserva el mejor (configuración del artículo)
El makespan devuelto por el modelo se recalcula de forma independiente a partir de la secuencia
de cada máquina (camino más largo en el grafo disyuntivo) para comprobar que el plan es factible.
"""
import argparse, os, sys, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jsspc.instances import read_instance, load_bks  # noqa: E402

FAM_ORLIB = ["ft", "abz", "orb", "la", "swv", "yn"]


def all_instances():
    out = []
    for fam in FAM_ORLIB:
        out += [(p, "ORLIB") for p in sorted((ROOT / f"data/raw/{fam}").glob("*.jsp"))]
    out += [(p, "TA") for p in sorted((ROOT / "data/raw/ta").glob("ta*.jsp"))]
    out += [(p, "DMU") for p in sorted((ROOT / "data/raw/dmu").glob("dmu*.jsp"))]
    return out


def makespan_from_sequences(inst, seq):
    """seq[k] = lista de operaciones (índice j*m + pos) en el orden en que la máquina k las procesa.
    Devuelve el makespan del plan semiactivo o lanza un error si las secuencias no son coherentes."""
    n, m = inst.n, inst.m
    P, M = inst.times, inst.machines
    # el código original no guarda la última operación en la matriz de secuencias (queda a -1):
    # se completa con la operación de esa máquina que falta
    seq = [list(s) for s in seq]
    for k in range(m):
        if -1 in seq[k]:
            have = {int(o) for o in seq[k] if o >= 0}
            miss = [j * m + pos for j in range(n) for pos in range(m) if M[j, pos] == k and j * m + pos not in have]
            seq[k] = [o for o in seq[k] if o >= 0] + miss
    start = np.full((n, m), -1.0)
    ptr = np.zeros(m, dtype=int)          # siguiente posición en la secuencia de cada máquina
    nxt = np.zeros(n, dtype=int)          # siguiente operación de cada trabajo
    jr, mr = np.zeros(n), np.zeros(m)
    done, total = 0, n * m
    while done < total:
        progress = False
        for k in range(m):
            if ptr[k] >= len(seq[k]):
                continue
            op = int(seq[k][ptr[k]]); j, pos = divmod(op, m)
            if nxt[j] != pos:
                continue
            if M[j, pos] != k:
                raise ValueError("operación asignada a una máquina incorrecta")
            s = max(jr[j], mr[k]); start[j, pos] = s
            jr[j] = mr[k] = s + P[j, pos]
            ptr[k] += 1; nxt[j] += 1; done += 1; progress = True
        if not progress:
            raise ValueError("secuencias con ciclo: plan no factible")
    return float((start + P).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(ROOT.parent / "SelfLabelingJobShop"))
    ap.add_argument("--model", default="checkpoints/PtrNet-B256.pt")
    ap.add_argument("--beta", type=int, nargs="+", default=[1, 128])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.repo)
    from PointerNet import GATEncoder
    from inout import load_data
    from sampling import sampling, greedy

    enc_w, dec = torch.load(os.path.join(a.repo, a.model), map_location="cpu", weights_only=False)
    enc = GATEncoder(15); enc.load_state_dict(enc_w); enc.eval(); dec.eval()
    bks = load_bks(ROOT / "data/bks.json")
    rows = []
    out_csv = ROOT / "results/eval_corsini.csv"
    tmpdir = Path(tempfile.mkdtemp())
    insts = all_instances()[: a.limit] if a.limit else all_instances()
    for p, fam in insts:
        inst = read_instance(p, p.stem, family=fam)
        inst.bks = bks[p.stem][0]
        # fichero limpio en el formato de Corsini (sin comentarios; UB en la línea n+2)
        f = tmpdir / f"{p.stem}.jsp"
        lines = [f"{inst.n} {inst.m}"] + [" ".join(f"{inst.machines[i, k]} {inst.times[i, k]}" for k in range(inst.m))
                                          for i in range(inst.n)] + [str(int(inst.bks))]
        f.write_text("\n".join(lines) + "\n")
        t0 = time.perf_counter()
        ins = load_data(str(f), device="cpu")
        t_load = time.perf_counter() - t0
        for beta in a.beta:
            torch.manual_seed(a.seed)
            t0 = time.perf_counter()
            with torch.no_grad():
                if beta == 1:
                    sols, mss = greedy(ins, enc, dec, device="cpu"); sols = sols.unsqueeze(0); mss = mss.view(-1)
                else:
                    sols, mss = sampling(ins, enc, dec, bs=beta, device="cpu"); mss = mss.view(-1)
            secs = time.perf_counter() - t0 + t_load
            b = int(torch.argmin(mss))
            cm = makespan_from_sequences(inst, sols[b].cpu().numpy())
            rows.append(dict(method=f"SPN_b{beta}", instance=inst.name, family=fam, size=inst.size, n=inst.n,
                             m=inst.m, makespan=cm, makespan_model=float(mss[b]), bks=inst.bks, seconds=secs,
                             gap_pct=100 * (cm / inst.bks - 1)))
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["method", "family"]).gap_pct.mean().round(2))
    print(df.groupby("method").gap_pct.mean().round(2))


if __name__ == "__main__":
    main()
