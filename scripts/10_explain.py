"""Explicabilidad de las reglas aprendidas.

  - LightGBM: valores SHAP exactos para árboles (TreeSHAP; Lundberg y Lee, 2017), calculados con la
    opción pred_contrib de LightGBM, sin dependencias adicionales. Se resume la media de |SHAP| por
    característica y el signo medio del efecto sobre las decisiones de validación.
  - Regresión logística: coeficientes estandarizados, que se leen como una regla de prioridad lineal.
Salida: results/explain.json y figures/fig_shap.png
"""
import json
import numpy as np, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import ROOT
from jsspc.features import FEATURE_NAMES

va = np.load(ROOT / "data/decisions_val.npz")
X = va["X"].astype(float)
gb = joblib.load(ROOT / "models/LGBM.joblib")
lr = joblib.load(ROOT / "models/LR.joblib")
contrib = gb.b.predict(X, num_iteration=gb.best_iteration, pred_contrib=True)[:, :-1]
mean_abs = np.abs(contrib).mean(0)
share = mean_abs / mean_abs.sum()
# dirección: correlación entre el valor de la característica y su contribución SHAP
direction = [float(np.corrcoef(X[:, k], contrib[:, k])[0, 1]) if X[:, k].std() > 0 else 0.0
             for k in range(X.shape[1])]
coef = lr.m.steps[1][1].coef_[0]
out = {"feature": FEATURE_NAMES, "shap_mean_abs": mean_abs.tolist(), "shap_share": share.tolist(),
       "shap_direction_corr": direction, "lr_std_coef": coef.tolist(), "n_rows": int(len(X))}
(ROOT / "results/explain.json").write_text(json.dumps(out, indent=1))

order = np.argsort(share)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
cols = ["#2a6f97" if direction[k] > 0 else "#c44536" for k in order]
ax[0].barh(np.array(FEATURE_NAMES)[order], share[order], color=cols)
ax[0].set_xlabel("Importancia SHAP (fracción de la media de |SHAP|)")
ax[0].set_title("LightGBM (azul: valor alto sube la prioridad)", fontsize=9)
ax[1].barh(np.array(FEATURE_NAMES)[order], coef[order], color=["#2a6f97" if c > 0 else "#c44536" for c in coef[order]])
ax[1].axvline(0, color="k", lw=0.6)
ax[1].set_xlabel("Coeficiente estandarizado")
ax[1].set_title("Regresión logística", fontsize=9)
fig.tight_layout(); fig.savefig(ROOT / "figures/fig_shap.png", dpi=200)
for k in order[::-1]:
    print(f"{FEATURE_NAMES[k]:14s} shap={share[k]:.3f} dir={direction[k]:+.2f} lr={coef[k]:+.2f}")
