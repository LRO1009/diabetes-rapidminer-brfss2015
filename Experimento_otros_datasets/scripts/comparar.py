"""Compara los tres experimentos sobre la misma pregunta: detectar diabeticos."""
import json
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
P = 35346 / 253680  # proporcion real de diabeticos
DIRS = {"ref012": ("referencia_3_clases", 2), "binario": ("binario_desbalanceado", 1),
        "balanceado": ("binario_balanceado_5050", 1)}


def vista_binaria(m, d, p=None):
    """Diabetico si/no a partir de la matriz (filas = predicho). p: prevalencia a la que reponderar."""
    M = np.array(m["matriz"], float)
    tpr = M[d, d] / M[:, d].sum()
    otros = [j for j in range(len(M)) if j != d]
    fpr = M[d, otros].sum() / M[:, otros].sum()
    if p is None:
        p = M[:, d].sum() / M.sum()
    marc = p * tpr + (1 - p) * fpr
    return dict(recall=tpr, falsos_pos=fpr, precision=p * tpr / marc, marcados=marc,
                accuracy=p * tpr + (1 - p) * (1 - fpr), costo=100 * p * (1 - tpr) + 20 * (1 - p) * fpr)


for clave, (carpeta, d) in DIRS.items():
    R = json.loads((EXP / carpeta / "resultados.json").read_text(encoding="utf-8"))
    e = R["eda"]
    print(f"\n########## {clave}")
    print("EDA", json.dumps(e, ensure_ascii=False))
    print("IG", list(R["pesos_IG"])[:7], "| chi2", list(R["pesos_chi2"])[:7])
    print("referencias", {k: round(v, 3) for k, v in R["referencias"].items()})
    a = R["arbol_sin_costos"]
    print("arbol sin costos acc %.4f recall_diab %.4f" % (a["accuracy"], a["recall_diab"]))
    print("curva", {n: (round(m["accuracy"], 3), round(m["recall_medio"], 3), round(m["costo"], 3)) for n, m in R["curva"].items()})
    for al, t in R["tabla"].items():
        for n, m in t.items():
            print(f"  {al:20s} N={n:>2} costo {m['costo']:.3f} acc {m['accuracy']:.4f} rm {m['recall_medio']:.4f} "
                  f"rd {m['recall_diab']:.3f} pd {m['precision_diab']:.3f} marc {m['marcados_diab']:.3f}")
    print("CV")
    for k, v in R["cv"].items():
        print("  ", k, {kk: (round(x[0], 4), round(x[1], 4)) for kk, x in v.items()})
    print("AUC", {o: {al: round(x[0], 4) for al, x in v.items()} for o, v in R["auc"].items()})
    print("coef std top", dict(sorted(R["coef_estandarizado"].items(), key=lambda kv: -abs(kv[1]))[:7]),
          "alcohol", R["coef_original"]["HvyAlcoholConsump"])
    print("sin BMI60", R["sin_BMI60"])
    print("--- Vista comun (diabetico si/no, prevalencia real), hold-out")
    for al in R["tabla"]:
        v = vista_binaria(R["tabla"][al]["21"], d, P)
        print(f"   {al:20s}", {k: round(float(x), 3) for k, x in v.items()})
