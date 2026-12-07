# jssp-compare

Comparativa de reglas de despacho clásicas (FIFO, SPT, LPT, MWKR, LWKR, MOPNR) frente a reglas aprendidas con
aprendizaje automático supervisado (regresión logística, Random Forest, LightGBM y su conjunto) en el
job-shop scheduling (JSSP). Código de apoyo del Trabajo Fin de Máster (Máster Universitario en Inteligencia
Artificial, UNIR), tercera entrega.

La guía detallada para montar el entorno de pruebas (Windows y Linux, versiones exactas, núcleos, modelo de grafos y
problemas frecuentes) acompaña a la memoria como documento aparte.

Todos los métodos se ejecutan en el mismo simulador (procedimiento de Giffler y Thompson), sobre las mismas
instancias y con las mismas métricas. Los benchmarks públicos no se redistribuyen: se descargan con un script.

## Estructura

| Ruta | Contenido |
|---|---|
| `jsspc/` | Paquete: lectura y generación de instancias, simulador, características, etiquetado, referencia CP-SAT, modelos y evaluación |
| `scripts/` | Pasos numerados 00 a 12 (ver más abajo) |
| `tests/` | Pruebas automáticas (valores de FT06 y factibilidad de los planes) |
| `data/ref/` | Soluciones de referencia de CP-SAT (entrenamiento y validación). Se versionan porque CP-SAT con varios hilos no es determinista |
| `results/` | Resultados en CSV y JSON que usa la memoria |
| `figures/` | Figuras de la memoria |
| `pilot/` | Código del experimento preliminar de la primera entrega (FIFO por inicio más temprano, solo para reproducir aquel resultado) |
| `requirements-lock.txt` | Versiones exactas del entorno principal con las que se obtuvieron los resultados |
| `requirements-gnn.txt` | Entorno separado para el modelo de Corsini et al. (2024) (PyTorch y PyTorch Geometric, CPU) |
| `run_all.sh` | Ejecuta todo el flujo de principio a fin |

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt   # versiones exactas (Python 3.12); requirements.txt solo fija mínimos
```

## Uso rápido

```bash
python -m pytest -q tests                           # comprobaciones del simulador
python scripts/00_download_benchmarks.py            # descarga benchmarks a data/raw (no se versiona)
python scripts/01_validate_simulator.py             # valida el simulador con FT06
python scripts/02_generate_reference.py --time-limit 6 --jobs 2   # instancias sintéticas + CP-SAT
python scripts/03_build_decisions.py                # decisiones etiquetadas
python scripts/04_train.py                          # entrenamiento y diagnóstico
python scripts/05_evaluate.py --jobs 2              # evaluación en OR-Library, Taillard y DMU
python scripts/05_evaluate.py --cpsat               # comparación con CP-SAT (subconjunto de 68 instancias)
python scripts/05_evaluate.py --cpsat --cpsat-all   # CP-SAT (10 s, 2 hilos) en las 242 instancias
python scripts/06_summarize.py                      # tablas y figuras
python scripts/07_case_study.py                     # caso de aplicación ilustrativo
python scripts/09_seeds.py --jobs 2                 # variabilidad entre 5 semillas (RF, LightGBM y cartera)
python scripts/10_explain.py                        # explicabilidad: SHAP de LightGBM y coeficientes de LR
python scripts/11_cores.py                          # opcional: CP-SAT con 2, 4, 6 y 8 hilos (~3 h, equipo con 12 procesadores lógicos)
```

El modelo de grafos de Corsini et al. (2024) se evalúa en un entorno aparte (`requirements-gnn.txt`), con su
repositorio clonado junto a este:

```bash
python scripts/08_corsini.py --repo ../SelfLabelingJobShop --beta 1 --threads 2
python scripts/12_corsini_train_cost.py --repo ../SelfLabelingJobShop --threads 2   # coste estimado de reentrenarlo (~5 min)
```

También puede ejecutarse el flujo principal con `bash run_all.sh` (unas 2 horas en 2 núcleos). Los tiempos dependen de la máquina.

## Valores de control (FT06)

FIFO 65, SPT 94, LPT 86, MWKR 67, LWKR 96, MOPNR 60 y óptimo CP-SAT 55.

## Reproducibilidad

- Valores de control: LightGBM elige 31 hojas y para en la iteración 412 (gap de validación 9,68 %); gap medio en las
  242 instancias: LightGBM 17,2 %, mejor regla clásica 29,5 %.

- Semillas fijas para generación de instancias (entrenamiento 1000+, validación 5000+), modelos y regla aleatoria (5 semillas).
- Las soluciones de referencia están en `data/ref/`; regenerarlas puede dar planes distintos con el mismo makespan o muy parecido.
- Los modelos entrenados (`models/`) y las decisiones (`data/decisions_*.npz`) no se versionan: se regeneran con los pasos 03 y 04.

## Licencia y datos

Los benchmarks pertenecen a sus autores (Beasley, Fisher y Thompson, Taillard, Demirkol et al., Adams et al., entre otros) y se
descargan de JSPLIB y del repositorio de Corsini et al. (2024). El modelo preentrenado de Corsini et al. no se incluye.
