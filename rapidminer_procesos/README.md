# Procesos de RapidMiner

Procesos del trabajo, hechos en **Altair AI Studio 2025.0.1**. Las instrucciones para importarlos están en el [README principal](../README.md#opción-b-rapidminer-trabajo-oficial).

El orden de las carpetas es el orden de ejecución. `01_Preparacion` va primero porque genera `diabetes_prep`, que leen casi todos los demás.

| Proceso | Qué hace |
|---|---|
| `1_Preparacion/01_Preparacion` | Agrega un id, nombra las clases, define el `label`, pasa 14 atributos a binominal y guarda `diabetes_prep` |
| `2_EDA/02_correlaciones` | Matriz de correlación sobre el dataset original |
| `2_EDA/02a_distribucion_clase_y_BMI` | Conteo y porcentaje por clase, estadísticas de BMI |
| `2_EDA/02b_distribucion_Age` | Registros por grupo de edad |
| `2_EDA/02c_clase_segun_HighBP_y_GenHlth` | Proporción de cada clase según presión alta y salud general |
| `2_EDA/02d_calidad_datos` | Valores faltantes y filas duplicadas |
| `3_Seleccion_atributos/03_seleccion_atributos` | Pesos por Information Gain y chi cuadrado |
| `3_Seleccion_atributos/03c_curva_error` | Error y recall contra la cantidad de atributos (árbol + MetaCost) |
| `4_Modelado/N21`, `N7`, `N3` | Árbol, Naive Bayes, Random Forest y regresión logística con MetaCost, según la cantidad de atributos |
| `4_Modelado/N10` | Regresión logística con 10 atributos |
| `4_Modelado/N21/07_arbol_sin_costos` | Árbol sin matriz de costos, para mostrar el efecto del desbalance |
| `4_Modelado/N21/08_referencias_costo` | Costo de predecir siempre la clase mayoritaria |
| `4_Modelado/CV` | Validación cruzada del modelo final (N = 21), de N = 7 y prueba sin BMI ≥ 60 |
| `4_Modelado/Arbol_visual/06_Arbol_visual` | Árbol poco profundo, solo para visualizar patrones |
| `5_ROC/05_ROC_*` y `05_AUC_*` | Curvas ROC y AUC de cada clase contra el resto |
| `5_ROC/05_coeficientes_Diabetico` | Coeficientes de la regresión logística |

El **modelo final** es `4_Modelado/N21/04_modelado_LR`, y su validación cruzada es `4_Modelado/CV/04_modelado_LR_N21_CV`.
