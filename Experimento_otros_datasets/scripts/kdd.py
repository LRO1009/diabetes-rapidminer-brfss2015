"""Proceso KDD completo en Python, replicando el hecho en RapidMiner.

Uso:  python kdd.py <ref012|binario|balanceado>
  ref012      dataset de 3 clases (el del proyecto); sirve para calibrar Python contra RapidMiner
  binario     diabetes_binary (desbalanceado)
  balanceado  diabetes_binary_5050split
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve

SEED = 1992
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Experimento_otros_datasets"
AZUL, NARANJA, GRIS, VERDE = "#2a6fdb", "#d9822b", "#6b7785", "#2f9e6e"
BINARIAS = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
            "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]

CFG = {
    # clases: 0 = sano / no diabetico. cost[predicho][real]
    "ref012": dict(csv="diabetes_012", out="referencia_3_clases", target="Diabetes_012",
                   clases=["Sano", "Pre-diabetico", "Diabetico"], diab=2,
                   cost=[[0, 50, 100], [10, 0, 30], [20, 5, 0]]),
    "binario": dict(csv="diabetes_binary", out="binario_desbalanceado", target="Diabetes_binary",
                    clases=["No diabetico", "Diabetico"], diab=1, cost=[[0, 100], [20, 0]]),
    "balanceado": dict(csv="diabetes_binary_5050split", out="binario_balanceado_5050", target="Diabetes_binary",
                       clases=["No diabetico", "Diabetico"], diab=1, cost=[[0, 100], [20, 0]]),
}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True, "savefig.dpi": 150, "savefig.bbox": "tight"})


class NaiveBayesMixto:
    """Como el Naive Bayes de RapidMiner: gaussiana para numericos, frecuencias (Laplace) para binarios."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.es_bin = np.array([c in BINARIAS for c in X.columns])
        A = X.to_numpy(float)
        B, N = A[:, self.es_bin], A[:, ~self.es_bin]
        self.prior = np.array([np.mean(y == c) for c in self.classes_])
        self.p1 = np.array([(B[y == c].sum(0) + 1) / ((y == c).sum() + 2) for c in self.classes_])
        self.mu = np.array([N[y == c].mean(0) for c in self.classes_])
        self.sd = np.array([N[y == c].std(0) + 1e-3 for c in self.classes_])
        return self

    def predict_proba(self, X):
        A = X.to_numpy(float)
        B, N = A[:, self.es_bin], A[:, ~self.es_bin]
        L = []
        for k in range(len(self.classes_)):
            ll = np.log(self.prior[k]) + B @ np.log(self.p1[k]) + (1 - B) @ np.log(1 - self.p1[k])
            z = (N - self.mu[k]) / self.sd[k]
            ll = ll - (0.5 * z ** 2 + np.log(self.sd[k])).sum(1)
            L.append(ll)
        L = np.array(L).T
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)


def aprendiz(nombre, seed=SEED):
    if nombre == "Arbol":
        # sklearn no tiene gain ratio ni la misma poda: entropia, profundidad 10, hojas >= 2
        return DecisionTreeClassifier(criterion="entropy", max_depth=10, min_samples_leaf=2,
                                      min_samples_split=4, random_state=seed)
    if nombre == "Naive Bayes":
        return NaiveBayesMixto()
    if nombre == "Random Forest":
        return RandomForestClassifier(n_estimators=100, criterion="entropy", max_depth=10,
                                      max_features="log2", n_jobs=-1, random_state=seed)
    if nombre == "Regresion Logistica":
        lr = LogisticRegression(C=np.inf, max_iter=2000)
        return make_pipeline(StandardScaler(), OneVsRestClassifier(lr))
    raise ValueError(nombre)


ALGOS = ["Arbol", "Naive Bayes", "Random Forest", "Regresion Logistica"]


def metacost(nombre, Xtr, ytr, Xte, cost, iteraciones=5):
    """MetaCost como lo implementa RapidMiner: bagging, promedio de probabilidades y minimo costo esperado."""
    rng = np.random.default_rng(SEED)
    C = np.array(cost, float)
    P = np.zeros((len(Xte), len(C)))
    for i in range(iteraciones):
        idx = rng.integers(0, len(Xtr), len(Xtr))
        m = aprendiz(nombre, SEED + i).fit(Xtr.iloc[idx], ytr[idx])
        P += m.predict_proba(Xte)
    P /= iteraciones
    return (P @ C.T).argmin(1)


def metricas(y, pred, cfg):
    k = len(cfg["clases"])
    M = np.zeros((k, k), int)
    np.add.at(M, (pred, y), 1)  # filas = predicho, columnas = real
    rec = np.diag(M) / np.maximum(M.sum(0), 1)
    pre = np.diag(M) / np.maximum(M.sum(1), 1)
    d = cfg["diab"]
    return dict(accuracy=float(np.trace(M) / M.sum()), recall_medio=float(rec.mean()),
                recall={c: float(r) for c, r in zip(cfg["clases"], rec)},
                precision={c: float(p) for c, p in zip(cfg["clases"], pre)},
                recall_diab=float(rec[d]), precision_diab=float(pre[d]),
                marcados_diab=float(M[d].sum() / M.sum()),
                costo=float((M * np.array(cfg["cost"])).sum() / M.sum()), matriz=M.tolist())


def pesos(X, y):
    """Information Gain y Chi cuadrado con 10 intervalos de igual ancho, normalizados (1 = mejor)."""
    def H(c):
        p = c[c > 0] / c.sum()
        return -(p * np.log2(p)).sum()
    base = H(np.bincount(y).astype(float))
    ig, chi = {}, {}
    for col in X.columns:
        v = X[col].to_numpy(float)
        if col not in BINARIAS:
            v = np.digitize(v, np.linspace(v.min(), v.max(), 11)[1:-1])
        T = pd.crosstab(v, y).to_numpy(float)
        ig[col] = base - sum(f.sum() / T.sum() * H(f) for f in T)
        E = np.outer(T.sum(1), T.sum(0)) / T.sum()
        chi[col] = ((T - E) ** 2 / E).sum()

    def norm(d):
        s = pd.Series(d)
        return ((s - s.min()) / (s.max() - s.min())).sort_values(ascending=False)
    return norm(ig), norm(chi)


def eda(df, cfg, out):
    y = df[cfg["target"]].to_numpy()
    nombres = cfg["clases"]
    cuenta = np.bincount(y)
    fig, ax = plt.subplots(figsize=(6, 4))
    b = ax.bar(nombres, cuenta, color=AZUL)
    ax.bar_label(b, [f"{c:,}\n({c / len(y):.1%})".replace(",", ".") for c in cuenta])
    ax.set_ylim(0, cuenta.max() * 1.18)
    ax.set_title("Distribucion de la clase")
    fig.savefig(out / "01_distribucion_clase.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(df.BMI, bins=range(12, 100, 2), color=AZUL); ax[0].set_title("BMI")
    ax[1].hist(df.Age, bins=np.arange(.5, 14.5), color=AZUL, rwidth=.9); ax[1].set_title("Age (categorias 1 a 13)")
    fig.savefig(out / "02_histogramas_BMI_Age.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([df.BMI[y == i] for i in range(len(nombres))], tick_labels=nombres, showfliers=False)
    ax.set_title("BMI por clase (sin mostrar atipicos)")
    fig.savefig(out / "03_BMI_por_clase.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, col in zip(ax, ["HighBP", "GenHlth"]):
        t = pd.crosstab(df[col], y, normalize="index") * 100
        base = np.zeros(len(t))
        for i, c in zip(t.columns, [AZUL, NARANJA, VERDE] if len(nombres) == 3 else [AZUL, NARANJA]):
            a.bar([str(int(v)) for v in t.index], t[i], bottom=base, color=c, label=nombres[i]); base += t[i].to_numpy()
        a.set_title(f"{col}: % por clase"); a.legend()
    fig.savefig(out / "04_HighBP_GenHlth_por_clase.png"); plt.close(fig)

    corr = df.corr()
    orden = corr[cfg["target"]].sort_values(ascending=False).index
    corr = corr.loc[orden, orden]
    fig, ax = plt.subplots(figsize=(11, 9)); ax.grid(False)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(orden)), orden, rotation=90); ax.set_yticks(range(len(orden)), orden)
    for i in range(len(orden)):
        for j in range(len(orden)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
    fig.colorbar(im); fig.savefig(out / "05_correlaciones.png"); plt.close(fig)

    num = df.drop(columns=[cfg["target"]])
    pares = num.corr().where(np.triu(np.ones((21, 21), bool), 1)).stack().abs().sort_values(ascending=False)
    return dict(filas=len(df), clases={n: int(c) for n, c in zip(nombres, cuenta)},
                faltantes=int(df.isna().sum().sum()), duplicados=int(df.duplicated().sum()),
                BMI_min=float(df.BMI.min()), BMI_max=float(df.BMI.max()),
                BMI_mediana={n: float(df.BMI[y == i].median()) for i, n in enumerate(nombres)},
                HighBP_pct_diab={str(int(v)): float(np.mean(y[df.HighBP == v] == cfg["diab"])) for v in (0, 1)},
                corr_clase=corr[cfg["target"]].drop(cfg["target"]).head(6).round(3).to_dict(),
                max_corr_atributos={f"{a}-{b}": round(float(v), 3) for (a, b), v in pares.head(4).items()})


def main(clave):
    cfg = CFG[clave]
    out = EXP / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "csv" / f"{cfg['csv']}_health_indicators_BRFSS2015.csv").astype(float)
    df[cfg["target"]] = df[cfg["target"]].astype(int)
    X, y = df.drop(columns=[cfg["target"]]), df[cfg["target"]].to_numpy()
    R = {}

    def guardar():
        (out / "resultados.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")

    print("EDA", flush=True)
    R["eda"] = eda(df, cfg, out)

    print("Seleccion de atributos", flush=True)
    ig, chi = pesos(X, y)
    R["pesos_IG"], R["pesos_chi2"] = ig.round(3).to_dict(), chi.round(3).to_dict()
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    for a, s, t, c in [(ax[0], ig, "Information Gain", AZUL), (ax[1], chi, "Chi cuadrado", GRIS)]:
        a.barh(s.index[::-1], s.values[::-1], color=c); a.set_title(t)
    fig.tight_layout(); fig.savefig(out / "06_pesos_atributos.png"); plt.close(fig)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=SEED)
    cols = {n: list(ig.index[:n]) for n in (21, 15, 10, 7, 5, 3)}
    R["referencias"] = {f"siempre {c}": metricas(yte, np.full(len(yte), i), cfg)["costo"]
                        for i, c in enumerate(cfg["clases"])}
    R["arbol_sin_costos"] = metricas(yte, aprendiz("Arbol").fit(Xtr, ytr).predict(Xte), cfg)

    print("Curva de error vs N", flush=True)
    R["curva"] = {n: metricas(yte, metacost("Arbol", Xtr[c], ytr, Xte[c], cfg["cost"]), cfg) for n, c in cols.items()}
    ns = sorted(R["curva"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for etiqueta, f, c in [("Error", lambda m: 1 - m["accuracy"], AZUL), ("Recall medio", lambda m: m["recall_medio"], NARANJA)]:
        v = [f(R["curva"][n]) for n in ns]
        ax.plot(ns, v, "o-", color=c, label=etiqueta)
        for n, val in zip(ns, v):
            ax.annotate(f"{val:.3f}", (n, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_ylim(0, 1); ax.set_xticks(ns); ax.set_xlabel("Cantidad de atributos"); ax.legend()
    ax.set_title("Arbol + MetaCost: error y recall medio vs N")
    fig.savefig(out / "07_curva_error_vs_N.png"); plt.close(fig)

    print("Algoritmos x conjuntos", flush=True)
    R["tabla"] = {}
    for a in ALGOS:
        R["tabla"][a] = {}
        for n in (21, 7, 3):
            R["tabla"][a][n] = metricas(yte, metacost(a, Xtr[cols[n]], ytr, Xte[cols[n]], cfg["cost"]), cfg)
            print(" ", a, n, round(R["tabla"][a][n]["costo"], 3), flush=True)
            guardar()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for axi, key, titulo, cmap in [(ax[0], "costo", "Costo por persona (menor = mejor)", "Blues_r"),
                                   (ax[1], "accuracy", "Accuracy", "Blues")]:
        M = np.array([[R["tabla"][a][n][key] for n in (21, 7, 3)] for a in ALGOS])
        axi.grid(False); axi.imshow(M, cmap=cmap, aspect="auto", alpha=.55)
        axi.set_xticks(range(3), ["N=21", "N=7", "N=3"]); axi.set_yticks(range(4), ALGOS); axi.set_title(titulo)
        for i in range(4):
            for j in range(3):
                axi.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center")
    fig.tight_layout(); fig.savefig(out / "08_tabla_algoritmos_x_conjuntos.png"); plt.close(fig)

    # candidatos a validacion cruzada: los 3 mejores del hold-out
    orden = sorted([(R["tabla"][a][n]["costo"], a, n) for a in ALGOS for n in (21, 7, 3)])
    candidatos = [(a, n) for _, a, n in orden[:3]]
    if ("Regresion Logistica", 21) not in candidatos:
        candidatos.append(("Regresion Logistica", 21))

    print("Validacion cruzada", candidatos, flush=True)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    R["cv"] = {}
    for a, n in candidatos:
        f = []
        for tr, te in skf.split(X, y):
            Xc = X[cols[n]]
            f.append(metricas(y[te], metacost(a, Xc.iloc[tr], y[tr], Xc.iloc[te], cfg["cost"]), cfg))
        R["cv"][f"{a} N={n}"] = {k: [float(np.mean([m[k] for m in f])), float(np.std([m[k] for m in f]))]
                                 for k in ("costo", "accuracy", "recall_medio", "recall_diab", "precision_diab", "marcados_diab")}
        guardar()

    print("ROC y AUC", flush=True)
    objetivos = {"Diabetico": cfg["diab"]}
    if clave == "ref012":
        objetivos["Pre-diabetico"] = 1
    R["auc"] = {}
    for obj, clase in objetivos.items():
        yb = (y == clase).astype(int)
        fig, ax = plt.subplots(figsize=(6, 5.5))
        R["auc"][obj] = {}
        for a, c in zip(ALGOS, [GRIS, VERDE, NARANJA, AZUL]):
            score, aucs = np.zeros(len(y)), []
            for tr, te in skf.split(X, yb):
                s = aprendiz(a).fit(X.iloc[tr], yb[tr]).predict_proba(X.iloc[te])[:, 1]
                score[te] = s; aucs.append(roc_auc_score(yb[te], s))
            R["auc"][obj][a] = [float(np.mean(aucs)), float(np.std(aucs))]
            fpr, tpr, _ = roc_curve(yb, score)
            ax.plot(fpr, tpr, color=c, label=f"{a} (AUC {np.mean(aucs):.3f})")
        ax.plot([0, 1], [0, 1], "--", color="black", lw=.8)
        ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
        ax.set_title(f"ROC: {obj} vs resto"); ax.legend(loc="lower right")
        fig.savefig(out / f"09_ROC_{obj}.png"); plt.close(fig)
        guardar()

    print("Coeficientes, arbol ilustrativo y prueba sin BMI >= 60", flush=True)
    yb = (y == cfg["diab"]).astype(int)
    lr = LogisticRegression(C=np.inf, max_iter=2000).fit(StandardScaler().fit_transform(X), yb)
    coef = pd.Series(lr.coef_[0], index=X.columns)
    R["coef_original"] = (coef / X.std(ddof=0)).round(3).to_dict()
    R["coef_estandarizado"] = coef.round(3).to_dict()
    s = coef.sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(s.index, s.values, color=[NARANJA if v < 0 else AZUL for v in s.values])
    ax.set_title("Regresion logistica: coeficientes estandarizados")
    fig.savefig(out / "10_coeficientes_LR.png"); plt.close(fig)

    arbol = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=200,
                                   random_state=SEED).fit(X, y)
    fig, ax = plt.subplots(figsize=(26, 10)); ax.grid(False)
    plot_tree(arbol, feature_names=list(X.columns), class_names=cfg["clases"], filled=True,
              proportion=True, ax=ax, fontsize=8)
    fig.savefig(out / "11_arbol_ilustrativo.png"); plt.close(fig)

    m = (df.BMI < 60).to_numpy()
    f = []
    for tr, te in skf.split(X[m], y[m]):
        f.append(metricas(y[m][te], metacost("Regresion Logistica", X[m].iloc[tr], y[m][tr], X[m].iloc[te], cfg["cost"]), cfg))
    R["sin_BMI60"] = {"filas_quitadas": int((~m).sum()),
                      **{k: [float(np.mean([r[k] for r in f])), float(np.std([r[k] for r in f]))]
                         for k in ("costo", "accuracy", "recall_medio")}}
    guardar()
    print("LISTO", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
