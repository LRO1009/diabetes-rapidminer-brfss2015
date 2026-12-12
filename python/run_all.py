"""Reproduce el análisis en Python, de punta a punta.

Uso, parado en la raíz del repositorio:

    python python/run_all.py              # réplica del trabajo (dataset de 3 clases)
    python python/run_all.py --todo       # además, los dos datasets binarios y su comparación
    python python/run_all.py --figuras    # además, las figuras del informe (Imagenes/)

Los CSV se esperan en la carpeta csv/ (vienen incluidos en el repositorio).
El trabajo oficial está hecho en RapidMiner; esto es una réplica en Python.
La regresión logística da prácticamente lo mismo; el árbol y el Random Forest difieren
porque scikit-learn no implementa el mismo algoritmo que RapidMiner.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "Experimento_otros_datasets"
CSV = {
    "ref012": "diabetes_012_health_indicators_BRFSS2015.csv",
    "binario": "diabetes_binary_health_indicators_BRFSS2015.csv",
    "balanceado": "diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
}
KAGGLE = "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"


def correr(args, etiqueta):
    print(f"\n=== {etiqueta} ===", flush=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONWARNINGS": "ignore::FutureWarning"}  # sklearn avisa por C=inf; no afecta el resultado
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env)
    if r.returncode != 0:
        sys.exit(f"Falló: {etiqueta} (código {r.returncode})")
    print(f"--- listo en {time.time() - t0:.0f} s", flush=True)


def resumen():
    f = EXP / "referencia_3_clases" / "resultados.json"
    R = json.loads(f.read_text(encoding="utf-8"))
    print("\n=== Resumen (dataset de 3 clases) ===")
    print("Costo medio por persona, hold-out 70/30 (menor = mejor):")
    print(f"  {'':22s}{'N=21':>8s}{'N=7':>8s}{'N=3':>8s}")
    for algo, t in R["tabla"].items():
        print(f"  {algo:22s}" + "".join(f"{t[n]['costo']:8.3f}" for n in ("21", "7", "3")))
    print("Validación cruzada de 5 folds (costo, desvío):")
    for k, v in R["cv"].items():
        print(f"  {k:28s}{v['costo'][0]:.3f} ± {v['costo'][1]:.3f}")
    print("AUC (uno contra el resto):")
    for clase, d in R["auc"].items():
        print(f"  {clase}: " + ", ".join(f"{a} {x[0]:.3f}" for a, x in d.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--todo", action="store_true", help="también los datasets binarios y la comparación")
    p.add_argument("--figuras", action="store_true", help="también las figuras del informe")
    a = p.parse_args()

    pedidos = ["ref012"] + (["binario", "balanceado"] if a.todo else [])
    faltan = [CSV[k] for k in pedidos if not (ROOT / "csv" / CSV[k]).exists()]
    if faltan:
        sys.exit("Faltan archivos en csv/:\n  " + "\n  ".join(faltan) + f"\nDescargalos de {KAGGLE}")

    for k in pedidos:
        correr([EXP / "scripts" / "kdd.py", k], f"Análisis completo: {k}")
    if a.todo:
        correr([EXP / "scripts" / "comparar.py"], "Comparación entre datasets")
    if a.figuras:
        correr([ROOT / "scripts_figuras" / "eda2.py", ROOT], "Figuras: edad y correlaciones")
        correr([ROOT / "scripts_figuras" / "pesos.py", ROOT / "Imagenes"], "Figura: pesos de atributos")
        correr([ROOT / "scripts_figuras" / "curva.py", ROOT / "Imagenes" / "Curva error vs atributos.png"],
               "Figura: error vs número de atributos")
    resumen()


if __name__ == "__main__":
    main()
