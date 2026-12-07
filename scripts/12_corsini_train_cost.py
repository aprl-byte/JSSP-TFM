"""Estimacion del coste de reentrenar el modelo de Corsini et al. (2024) en CPU.

No entrena el modelo: mide el tiempo y la memoria de un paso de entrenamiento (muestreo de beta
soluciones + retropropagacion de la mejor), igual que hace train.py del repositorio original, para
una instancia de cada tamano del conjunto de entrenamiento de los autores (dataset5k, 5 000 por tamano).
Cada medida se ejecuta en un proceso aparte para que un fallo por falta de memoria no detenga el resto.
Si un tamano no cabe en memoria con beta, se mide con beta/4 y se extrapola de forma lineal (marcado
como estimado).

Uso (desde la raiz de JSSP-TFM, con el entorno .venv-gnn activado):
    python scripts/12_corsini_train_cost.py --repo ../SelfLabelingJobShop --beta 128 --threads 2
Salida: results/corsini_train_cost.json
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ["10x10", "15x10", "15x15", "20x10", "20x15", "20x20"]
PER_SIZE, EPOCHS = 5000, 20

STEP = r'''
import sys, time, torch
sys.path.insert(0, sys.argv[1]); import os; os.chdir(sys.argv[1])
import sampling as stg
from PointerNet import GATEncoder
from inout import load_data
torch.set_num_threads(int(sys.argv[4])); torch.manual_seed(0)
enc_w, dec = torch.load('checkpoints/PtrNet-B256.pt', map_location='cpu', weights_only=False)
ts = []
for k in range(2):
    ins = load_data(f'dataset5k/{sys.argv[2]}_{k}.jsp')
    enc = GATEncoder(ins['x'].shape[1], hidden_size=64, embed_size=128); enc.load_state_dict(enc_w)
    t = time.time()
    trajs, logits, mss = stg.sample_training(ins, enc, dec, bs=int(sys.argv[3]), device='cpu')
    ms, a = mss.min(-1); torch.nn.CrossEntropyLoss()(logits[a], trajs[a]).backward()
    ts.append(time.time() - t)
def peak_gb():
    if sys.platform == 'win32':  # memoria maxima del proceso en Windows
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + \
                       [(n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                        'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage',
                        'PeakPagefileUsage')]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL('kernel32'); ps = ctypes.WinDLL('psapi')
        k.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 1e9
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
try:
    gb = peak_gb()
except Exception:
    gb = float('nan')
print(min(ts), gb)
'''


def step(repo, size, beta, threads):
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", STEP, repo, size, str(beta), str(threads)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or "").strip().splitlines()
        print(f"  {size} con beta={beta} no se pudo completar. Ultimo mensaje: {err[-1] if err else 'sin mensaje (falta de memoria)'}",
              flush=True)
        return None
    s, gb = r.stdout.strip().split()[-2:]
    return float(s), float(gb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="../SelfLabelingJobShop")
    ap.add_argument("--beta", type=int, default=128)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    try:
        import torch, torch_geometric  # noqa: F401
    except ImportError:
        sys.exit("Falta PyTorch o PyTorch Geometric: activa el entorno .venv-gnn (no el .venv principal).")
    for f in ("checkpoints/PtrNet-B256.pt", "dataset5k/10x10_0.jsp"):
        if not os.path.exists(os.path.join(repo, f)):
            sys.exit(f"No se encuentra {f} en {repo}: revisa la ruta --repo")
    rows = []
    for size in SIZES:
        r = step(repo, size, a.beta, a.threads)
        if r is not None:
            rows.append(dict(size=size, seconds=r[0], gb=r[1], estimated=False, failed_full=False))
        else:
            q = step(repo, size, a.beta // 4, a.threads)
            if q is None:
                sys.exit(f"Error tambien con beta={a.beta // 4} en {size}: revisa el entorno y la ruta --repo")
            rows.append(dict(size=size, seconds=q[0] * 4, gb=q[1] * 4, estimated=True, failed_full=True))
        print(rows[-1], flush=True)
    epoch_s = sum(r["seconds"] for r in rows) * PER_SIZE
    out = dict(beta=a.beta, threads=a.threads, per_size=PER_SIZE, epochs=EPOCHS, steps=rows,
               epoch_hours=epoch_s / 3600, total_days=epoch_s * EPOCHS / 86400)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results/corsini_train_cost.json", "w"), indent=1)
    print(f"Una epoca: {out['epoch_hours']:.0f} h; {EPOCHS} epocas: {out['total_days']:.0f} dias")


if __name__ == "__main__":
    main()
