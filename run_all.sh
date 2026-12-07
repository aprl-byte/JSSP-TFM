#!/usr/bin/env bash
# Reproduce todos los resultados de la memoria (unas 2 horas en un equipo de 2 núcleos).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
python -m pytest -q tests
python scripts/00_download_benchmarks.py
python scripts/01_validate_simulator.py
python scripts/02_generate_reference.py --time-limit 6 --jobs 2   | tee logs/02_generate_reference.log
python scripts/03_build_decisions.py
python scripts/04_train.py                                          | tee logs/04_train.log
python scripts/05_evaluate.py --jobs 2                              | tee logs/05_evaluate.log
python scripts/05_evaluate.py --cpsat                               | tee logs/05_evaluate_cpsat.log
python scripts/05_evaluate.py --cpsat --cpsat-all                   | tee logs/05_cpsat_all.log
python scripts/06_summarize.py
python scripts/07_case_study.py
python scripts/10_explain.py                                        | tee logs/10_explain.log
# opcional (~3 h, requiere 8 CPU lógicas): python scripts/11_cores.py | tee logs/11_cores.log
python scripts/09_seeds.py --jobs 2                                 | tee logs/09_seeds.log
# Modelo de Corsini et al. (2024): requiere el entorno .venv-gnn (ver la guía del entorno) y se ejecuta aparte:
#   ../.venv-gnn/bin/python scripts/08_corsini.py --beta 1 --threads 2
# Después conviene repetir 06_summarize.py para que la Figura de calidad frente a tiempo incluya el modelo SPN.
