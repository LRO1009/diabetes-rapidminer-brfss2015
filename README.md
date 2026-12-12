# Predicción del estado de diabetes a partir de indicadores de salud

Clasificación de personas en **sanas, pre-diabéticas o diabéticas** con 21 indicadores de una encuesta telefónica (BRFSS 2015, CDC), usando minería de datos sensible a costos.

Proyecto final de *Técnicas Avanzadas en Análisis de Datos* (Ingeniería en Informática, 2026). El modelado está hecho en **RapidMiner**; este repositorio incluye además una **réplica en Python** que se puede ejecutar con un solo comando.

## Resultados principales

| Indicador | Valor |
|---|---|
| Modelo elegido | Regresión logística + MetaCost, 21 atributos |
| Costo medio por persona (validación cruzada) | 7,769 ± 0,080 |
| Reducción de costo frente a predecir siempre «Sano» | cerca del 47 % |
| AUC Diabético / Pre-diabético | 0,822 / 0,701 |
| Diabéticos detectados | alrededor del 53 % (precisión cercana al 39 %) |

El modelo sirve como apoyo de tamizaje (a quién controlar primero), **no como diagnóstico**.

![Costo medio y recall medio por algoritmo y conjunto de atributos](figuras/tabla_algoritmos_por_conjunto.png)

## Inicio rápido

Probado en Windows con Python 3.12.

```
git clone https://github.com/LRO1009/diabetes-rapidminer-brfss2015.git
cd diabetes-rapidminer-brfss2015

python -m venv .venv
.venv\Scripts\activate            # en Linux o macOS: source .venv/bin/activate
pip install -r python/requirements.txt

python python/run_all.py
```

Los datos vienen incluidos. El análisis tarda unos 7 minutos en una PC de 8 núcleos y termina con un resumen en pantalla. Más detalles en [Cómo reproducirlo](#cómo-reproducirlo).

## Datos

- **Dataset:** [Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) (Teboul, 2021), derivado del BRFSS 2015 del CDC de Estados Unidos. Licencia CC0.
- **Tamaño:** 253.680 filas y 22 columnas (la clase y 21 atributos), sin valores faltantes.
- **Clases:** Sano 213.703 (84,2 %) · Diabético 35.346 (13,9 %) · Pre-diabético 4.631 (1,8 %).
- **Archivos:** `csv/` tiene las tres versiones del dataset. El trabajo usa la de 3 clases (`012`); las dos binarias se usan en un [experimento aparte](Experimento_otros_datasets/README.md).

## Método

1. **Preparación:** clase como `label` con nombres, atributos 0/1 como binominales. Se conservaron los duplicados (9,4 %) y los valores extremos de BMI (una prueba sin BMI ≥ 60 no cambió el resultado de forma apreciable).
2. **Selección de atributos:** ranking por Information Gain, contrastado con chi cuadrado. Se probaron N = 21, 15, 10, 7, 5 y 3, y se compararon los modelos con 21, 7 y 3.
3. **Costos:** con estas clases la accuracy engaña (predecir siempre «Sano» da 84,2 %), así que los modelos se comparan por costo medio por persona y recall medio.
4. **Modelos:** árbol de decisión, Naive Bayes, Random Forest y regresión logística, todos con **MetaCost** (5 iteraciones). Partición 70/30 estratificada (semilla 1992) y validación cruzada de 5 folds para la decisión final.
5. **ROC y AUC:** cada clase contra el resto, sin MetaCost.

**Matriz de costos** (filas = clase predicha, columnas = clase real). Es una escala heurística de gravedad, no un criterio médico ni un costo económico:

| Predicho \ Real | Sano | Diabético | Pre-diabético |
|---|---|---|---|
| Sano | 0 | 100 | 50 |
| Diabético | 20 | 0 | 5 |
| Pre-diabético | 10 | 30 | 0 |

## Comparación de modelos

Costo medio por persona (menor = mejor), resultados de RapidMiner sobre 76.104 casos de prueba:

| Modelo | N = 21 | N = 7 | N = 3 |
|---|---|---|---|
| Árbol de decisión | 8,739 | 8,652 | 11,216 |
| Naive Bayes | 8,808 | 8,184 | 8,547 |
| Random Forest | 8,182 | 8,109 | 8,496 |
| **Regresión logística** | **7,798** | 7,952 | 8,547 |

La elección de 21 atributos sobre 7 se confirmó con validación cruzada: 7,769 ± 0,080 contra 7,907 ± 0,071.

![Error y recall medio según la cantidad de atributos](figuras/curva_error_vs_atributos.png)

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| [`rapidminer_procesos/`](rapidminer_procesos/README.md) | Los procesos `.rmp`, en orden de ejecución |
| `python/` | `run_all.py` y `requirements.txt` |
| [`Experimento_otros_datasets/`](Experimento_otros_datasets/README.md) | Réplica en Python, resultados y comparación entre datasets |
| `scripts_figuras/` | Scripts de matplotlib y los pesos de atributos que usan |
| `figuras/` | Figuras del proyecto, hechas con Python a partir de valores de RapidMiner y de los datos |
| `csv/` | Datos |

## Cómo reproducirlo

### Opción A: Python (réplica del análisis)

Seguir el [inicio rápido](#inicio-rápido). `run_all.py` hace el análisis completo del dataset de 3 clases: exploración, pesos de atributos, curva de error, los 4 algoritmos con MetaCost, validación cruzada, ROC/AUC, coeficientes y árbol ilustrativo. Deja las figuras y `resultados.json` en `Experimento_otros_datasets/referencia_3_clases/`.

| Opción | Efecto |
|---|---|
| `--todo` | Agrega los dos datasets binarios y su comparación |
| `--figuras` | Regenera las figuras de `figuras/` (la tabla por algoritmo es estática) |

Con las dos opciones tarda unos 13 minutos. Los resultados usan semilla 1992: en Windows, con Python 3.12 y scikit-learn 1.10, una corrida desde un clon nuevo reprodujo los archivos publicados. Con otras versiones pueden aparecer diferencias pequeñas.

**Diferencias con RapidMiner:** la regresión logística da prácticamente lo mismo (costo en validación cruzada 7,769; AUC diabético 0,822). El árbol y el Random Forest difieren porque scikit-learn no implementa el mismo algoritmo; en Python el Random Forest queda apenas mejor (7,679). **Las cifras oficiales son las de RapidMiner**; la réplica sirve para verificar el método y para explorar.

### Opción B: RapidMiner (trabajo oficial)

1. Crear una carpeta `ProyectoDiabetes` en el Local Repository e importar ahí `csv/diabetes_012_health_indicators_BRFSS2015.csv` (coma como separador, primera fila con los nombres).
2. Copiar dentro de esa carpeta el contenido de `rapidminer_procesos/` y ejecutar primero `1_Preparacion/01_Preparacion`. Los demás procesos leen `diabetes_prep` con rutas relativas.
3. La regresión logística de H2O tiene `reproducible = false`, así que los resultados pueden variar en el tercer decimal.

## Limitaciones

- La mayoría de las comparaciones usan una sola partición 70/30; en RapidMiner, la validación cruzada se hizo solo para la regresión logística con N = 7 y N = 21.
- Los pesos de atributos se calcularon antes de separar entrenamiento y prueba (fuga leve de información para N < 21) y los filtros no detectan redundancia.
- La curva de error contra N se hizo con árbol + MetaCost, no con el modelo final.
- Los costos son supuestos y los datos son autorreportados, incluida la clase.
- La clase pre-diabética es casi impredecible con estos datos (precisión cercana al 3 %).
- El MetaCost de RapidMiner no reetiqueta ni reentrena como en el artículo original (Domingos, 1999): entrena varios modelos con bootstrap, promedia sus probabilidades y elige la clase de menor costo esperado.

## Licencia

El código se publica con licencia [MIT](LICENSE) (© 2026 Luciano Olmos). Los datos de `csv/` no están alcanzados por esa licencia: son el dataset de Teboul, publicado como CC0.

## Contacto

Consultas o comentarios: olmosluciano9@gmail.com

---

*Parte del código y de los procesos se desarrolló con asistencia de Claude (Anthropic). Las decisiones y la validación de los resultados son del autor.*
