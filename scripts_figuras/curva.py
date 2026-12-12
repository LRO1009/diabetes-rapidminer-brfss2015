"""Figura: tasa de error y recall medio según la cantidad de atributos.

Los valores salen del Log del proceso 03c_curva_error de RapidMiner
(Information Gain + árbol de decisión + MetaCost).

Uso: python scripts_figuras/curva.py figuras/curva_error_vs_atributos.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N   = [3, 5, 7, 10, 15, 21]
err = [0.212, 0.445, 0.443, 0.445, 0.437, 0.437]
rec = [0.423, 0.474, 0.478, 0.480, 0.481, 0.481]

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e3e7eb"
BLUE, ORANGE = "#2a6fdb", "#d9822b"

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)
for ax, y, color, title, ylabel in [
    (axes[0], err, BLUE, "Tasa de error", "Tasa de error"),
    (axes[1], rec, ORANGE, "Recall medio entre clases", "Recall medio"),
]:
    ax.plot(N, y, color=color, lw=2, marker="o", ms=7, mfc=color, mec="white", mew=1.5)
    for x, v in zip(N, y):
        ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, 0.6)
    ax.set_xticks(N)
    ax.set_xlabel("Número de atributos (N)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)

fig.suptitle("Error y recall medio según la cantidad de atributos (Information Gain, Árbol de decisión + MetaCost)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = sys.argv[1]
fig.savefig(out, facecolor="white")
print("ok", out)
