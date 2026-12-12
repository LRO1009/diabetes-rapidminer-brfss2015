"""Figura: ranking de atributos por Information Gain y chi cuadrado.

Los pesos salen del proceso 03_seleccion_atributos de RapidMiner y están en datos/.

Uso: python scripts_figuras/pesos.py figuras
"""
import sys, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def leer(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\|\s*([A-Za-z]+)\s*\|\s*([0-9.]+)\s*\|", line)
        if m:
            rows.append((m.group(1), float(m.group(2))))
    return rows

base = sys.argv[1]  # carpeta de salida
datos = Path(__file__).resolve().parent / "datos"
chi = leer(datos / "pesos_chi_cuadrado.md")
ig = leer(datos / "pesos_information_gain.md")
assert len(chi) == 21 and len(ig) == 21

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e3e7eb"
BLUE, SLATE = "#2a6fdb", "#6b7785"

fig, axes = plt.subplots(1, 2, figsize=(11, 7), dpi=160)
for ax, data, color, title in [
    (axes[0], ig, BLUE, "Information Gain (ranking principal)"),
    (axes[1], chi, SLATE, "Chi cuadrado (contraste)"),
]:
    names = [d[0] for d in data][::-1]
    vals = [d[1] for d in data][::-1]
    ax.barh(names, vals, color=color, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.12)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel("Peso normalizado (1 = atributo más informativo)", color=MUTED)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK, length=0)
fig.suptitle("Importancia de los 21 atributos según dos técnicas de selección", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(base + "/pesos_atributos.png", facecolor="white")
print("ok")
