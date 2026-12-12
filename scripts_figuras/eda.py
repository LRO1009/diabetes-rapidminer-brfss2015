"""Figuras del análisis exploratorio: distribución de la edad y matriz de correlación.

Uso: python scripts_figuras/eda.py .      (raíz del repositorio; lee csv/ y escribe en figuras/)
"""
import sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base = sys.argv[1]
d = pd.read_csv(base + "/csv/diabetes_012_health_indicators_BRFSS2015.csv")
out = base + "/figuras/"
INK, MUTED, GRID, BLUE = "#1f2933", "#6b7785", "#e3e7eb", "#2a6fdb"

# ---- Histograma de Age (barras, 1 por categoria) ----
labels = ["18-24","25-29","30-34","35-39","40-44","45-49","50-54","55-59","60-64","65-69","70-74","75-79","80+"]
c = d.Age.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
ax.bar(range(13), c.values, color=BLUE, width=0.72)
for i, v in enumerate(c.values):
    ax.text(i, v + 500, f"{v:,}".replace(",", "."), ha="center", fontsize=8, color=INK)
ax.set_xticks(range(13))
ax.set_xticklabels([f"{i+1}\n{l}" for i, l in enumerate(labels)], fontsize=8.5)
ax.set_xlabel("Categoría de edad (código y rango en años)", color=MUTED)
ax.set_ylabel("Cantidad de personas", color=MUTED)
ax.set_title("Distribución de Age (13 categorías)", loc="left", fontsize=12, color=INK, fontweight="bold")
ax.set_ylim(0, 37000)
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=MUTED, length=0)
fig.tight_layout(); fig.savefig(out + "histograma_edad.png", facecolor="white"); plt.close(fig)

# ---- Matriz de correlacion (Pearson) ----
corr = d.corr(method="pearson")
order = corr["Diabetes_012"].abs().sort_values(ascending=False).index.tolist()
order = ["Diabetes_012"] + [o for o in order if o != "Diabetes_012"]
M = corr.loc[order, order]
cmap = LinearSegmentedColormap.from_list("div", ["#d9822b", "#f2f2f2", "#2a6fdb"])
fig, ax = plt.subplots(figsize=(11, 9.5), dpi=160)
im = ax.imshow(M.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(order))); ax.set_yticks(range(len(order)))
ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8.5, color=INK)
ax.set_yticklabels(order, fontsize=8.5, color=INK)
for i in range(len(order)):
    for j in range(len(order)):
        v = M.values[i, j]
        if i != j and abs(v) >= 0.25:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=INK)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Correlación de Pearson", color=MUTED)
cb.outline.set_visible(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("Matriz de correlación (atributos ordenados por su correlación con la clase)\nSe muestran los valores con |r| ≥ 0,25",
             loc="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(out + "matriz_correlacion.png", facecolor="white"); plt.close(fig)

# ---- resumen de texto ----
print("Corr con la clase (Diabetes_012 como 0/1/2):")
print(corr["Diabetes_012"].drop("Diabetes_012").sort_values(key=abs, ascending=False).round(3).head(12).to_string())
u = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
u = u[[i for i in u.index if "Diabetes_012" not in i]]
print("\nPares de atributos mas correlacionados:")
print(u.sort_values(key=abs, ascending=False).round(3).head(10).to_string())
