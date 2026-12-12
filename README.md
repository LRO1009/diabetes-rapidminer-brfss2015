# Predicción del estado de diabetes con RapidMiner (BRFSS 2015)

Proyecto final de *Técnicas Avanzadas en Análisis de Datos* (Ingeniería en Informática, 2026).

Clasifica a una persona como **sana, pre-diabética o diabética** a partir de 21 indicadores de salud, hábitos y datos sociodemográficos de una encuesta telefónica del CDC. Todo el modelado y la evaluación están hechos en **RapidMiner (Altair AI Studio 2025.0.1)**. Python se usó solo para dibujar algunas figuras y para un experimento aparte.

Este repositorio contiene los procesos de RapidMiner, los scripts y las figuras. No incluye el informe ni el video de la entrega.

## Datos

- **Dataset:** [Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) (Teboul, 2021), derivado del BRFSS 2015 del CDC. Se usa el archivo `diabetes_012_health_indicators_BRFSS2015.csv`.
- **Tamaño:** 253.680 filas y 22 columnas (la clase y 21 atributos), sin valores faltantes.
- **Clase:** Sano 213.703 (84,2 %) · Diabético 35.346 (13,9 %) · Pre-diabético 4.631 (1,8 %).
- Los CSV **no están en el repositorio**: hay que descargarlos de Kaggle.

## Enfoque

1. **Preparación:** id, clase como `label` con nombres (Sano / Pre-diabético / Diabético), 14 atributos binarios pasados a binominal. Se conservaron los duplicados (9,4 %) y los valores extremos de BMI (una prueba sin BMI ≥ 60 no cambió el resultado).
2. **Selección de atributos:** ranking por Information Gain (principal) y chi cuadrado (contraste). Se probaron N = 21, 15, 10, 7, 5 y 3, y se trabajó con 21, 7 y 3.
3. **Evaluación con costos:** la accuracy engaña con estas clases (predecir siempre «Sano» da 84,2 %). Se definió una matriz de costos y se comparó por **costo medio por persona**, junto con el recall medio.
4. **Modelos:** árbol de decisión, Naive Bayes, Random Forest y regresión logística, todos envueltos en **MetaCost** (5 iteraciones). Partición 70/30 estratificada con semilla 1992 y validación cruzada de 5 folds para la decisión final.
5. **ROC y AUC:** cada clase contra el resto, sin MetaCost.

**Matriz de costos** (filas = clase predicha, columnas = clase real). Los valores son una escala heurística de gravedad, no un criterio médico ni costos económicos:

| Predicho \ Real | Sano | Diabético | Pre-diabético |
|---|---|---|---|
| Sano | 0 | 100 | 50 |
| Diabético | 20 | 0 | 5 |
| Pre-diabético | 10 | 30 | 0 |

## Resultados

Costo medio por persona (menor = mejor), hold-out 70/30 con 76.104 casos de prueba:

| Modelo | N = 21 | N = 7 | N = 3 |
|---|---|---|---|
| Árbol de decisión | 8,739 | 8,652 | 11,216 |
| Naive Bayes | 8,808 | 8,184 | 8,547 |
| Random Forest | 8,182 | 8,109 | 8,496 |
| **Regresión logística** | **7,798** | 7,952 | 8,547 |

- **Modelo final:** regresión logística + MetaCost con los 21 atributos. En validación cruzada (5 folds) dio un costo de 7,769 ± 0,080, contra 7,907 ± 0,071 con 7 atributos.
- **Referencia:** predecir siempre «Sano» cuesta 14,85, así que el modelo reduce el costo cerca de un 47 %.
- **AUC (regresión logística, sin MetaCost):** 0,822 ± 0,002 para Diabético contra el resto y 0,701 ± 0,005 para Pre-diabético contra el resto.
- **Alcance real:** detecta alrededor del 53 % de los diabéticos y cerca del 39 % de los que marca como diabéticos lo son. Sirve como apoyo de tamizaje, no como diagnóstico. La clase pre-diabética es casi impredecible (precisión de alrededor del 3 %).

Figuras generadas con Python a partir de valores de RapidMiner:

![Error y recall según N](Imagenes/Curva%20error%20vs%20atributos.png)
![Costo y recall por algoritmo y conjunto](Imagenes/Tabla%20algoritmos%20x%20conjuntos.png)

## Estructura

```
rapidminer_procesos/        procesos .rmp de RapidMiner, en el orden de ejecución
  1_Preparacion/              01_Preparacion  (genera diabetes_prep)
  2_EDA/                      correlaciones, distribuciones y calidad de datos
  3_Seleccion_atributos/      pesos IG y chi cuadrado; curva de error vs N
  4_Modelado/                 N21, N7, N3, N10, CV y árbol ilustrativo
  5_ROC/                      curvas ROC, AUC y coeficientes de la regresión logística
scripts_figuras/            curva.py, eda2.py, pesos.py (figuras con matplotlib)
Imagenes/                   figuras y los pesos de atributos usados por pesos.py
Experimento_otros_datasets/ réplica en Python con los datasets binarios (ver COMPARACION.md)
```

## Cómo reproducirlo

**RapidMiner**
1. Crear una carpeta `ProyectoDiabetes` en el Local Repository e importar ahí el CSV `diabetes_012_health_indicators_BRFSS2015` (coma como separador, primera fila con los nombres).
2. Copiar dentro de esa carpeta el contenido de `rapidminer_procesos/` y ejecutar primero `1_Preparacion/01_Preparacion`, que guarda `diabetes_prep`. Los demás procesos lo leen con rutas relativas.
3. Los procesos de modelado usan semilla 1992. La regresión logística de H2O tiene `reproducible = false`, así que los resultados pueden variar en el tercer decimal.

**Scripts de figuras** (Python con pandas, numpy y matplotlib). Cada uno recibe una ruta como argumento:
```
python scripts_figuras/curva.py "<ruta del PNG de salida>"
python scripts_figuras/pesos.py "<carpeta Imagenes>"
python scripts_figuras/eda2.py  "<carpeta del proyecto>"   # espera los CSV en <carpeta>/csv/
```

**Experimento con otros datasets** (además requiere scikit-learn y los tres CSV de Kaggle en `csv/`):
```
python Experimento_otros_datasets/scripts/kdd.py ref012|binario|balanceado
python Experimento_otros_datasets/scripts/comparar.py
```
Este experimento es exploratorio y no forma parte del modelado entregado. Concluye que usar los datasets binarios no mejora la capacidad de detección (AUC ≈ 0,82 en los tres).

## Limitaciones

- La mayoría de las comparaciones usan una sola partición 70/30. Solo la regresión logística con N = 7 y N = 21 tiene validación cruzada.
- Los pesos de atributos se calcularon antes de separar entrenamiento y prueba (fuga leve para N < 21), y los filtros no detectan redundancia.
- La curva de error contra N se hizo con árbol + MetaCost, no con el modelo final.
- Los costos son supuestos, y los datos son autorreportados, incluida la clase.
- El MetaCost de RapidMiner no reetiqueta ni reentrena como en el artículo original: entrena varios modelos con bootstrap, promedia sus probabilidades y elige la clase de menor costo esperado al predecir.

## Contacto

Consultas o comentarios: olmosluciano9@gmail.com

## Nota

Parte del código y de los procesos se desarrolló con asistencia de Claude (Anthropic). Las decisiones y la validación de los resultados son del autor.
