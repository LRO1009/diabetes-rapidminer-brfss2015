# ¿Habría salido mejor con otro dataset? (experimento en Python, 28-nov-2026)

Experimento exploratorio. **No reemplaza ni modifica el trabajo entregable**, que está hecho en RapidMiner.

## Respuesta corta
**No.** Los tres datasets separan igual de bien a los diabéticos (AUC ≈ 0,82). Cambian los números de la tabla, no la capacidad del modelo. El binario desbalanceado es **más fácil de explicar**, no mejor.

## Cómo están armados
| Dataset | Filas | Clases |
|---|---|---|
| 012 (el del proyecto) | 253.680 | 213.703 sanos, 4.631 pre, 35.346 diabéticos |
| binary | 253.680 | 218.334 no diabéticos (**incluye los 4.631 pre**), 35.346 diabéticos |
| 5050split | 70.692 | 35.346 y 35.346 |

## Calibración: Python contra RapidMiner (dataset 012)
| Medida (Reg. Logística N=21) | RapidMiner | Python |
|---|---|---|
| Costo, hold-out | 7,798 | 7,814 |
| Costo, validación cruzada | 7,769 | 7,769 |
| AUC diabético | 0,822 | 0,822 |
| AUC pre-diabético | 0,701 | 0,700 |

La regresión logística replica casi exacto. El árbol y Random Forest **no**: scikit-learn no implementa lo mismo (árbol N=21: 7,816 contra 8,739; Random Forest: 7,693 contra 8,182). El ranking de ganancia de información también cambia algo por la forma de discretizar. Por eso los datasets se comparan **Python contra Python**.

## AUC diabético vs resto (la comparación más limpia; no depende de costos ni umbral)
| Algoritmo | 012 | binary | 5050 |
|---|---|---|---|
| Árbol | 0,811 | 0,811 | 0,806 |
| Naive Bayes | 0,797 | 0,797 | 0,799 |
| Random Forest | 0,826 | 0,826 | 0,828 |
| Reg. Logística | 0,822 | 0,822 | 0,825 |

012 y binary dan idéntico porque la pregunta "diabético sí o no" es exactamente la misma en ambos.

## Costo por persona dentro de cada dataset (hold-out, N=21 / 7 / 3)
**Las columnas NO se comparan entre sí:** cambian las clases, la matriz y las proporciones.

| Algoritmo | 012 | binary | 5050 |
|---|---|---|---|
| Árbol | 7,816 / 7,898 / 8,439 | 8,119 / 8,143 / 8,624 | 7,955 / 8,055 / 8,316 |
| Naive Bayes | 8,831 / 8,163 / 8,582 | 8,926 / 8,322 / 8,744 | 11,844 / 9,324 / 8,766 |
| Random Forest | 7,693 / 7,798 / 8,430 | 7,955 / 7,989 / 8,598 | 7,818 / 7,793 / 8,316 |
| Reg. Logística | 7,814 / 7,966 / 8,500 | 8,063 / 8,163 / 8,756 | 7,778 / 7,894 / 8,430 |
| Referencia sin modelo (la mejor) | 12,604 | 13,934 | 10,000 |

Validación cruzada, mejor de cada uno: 012 Random Forest 7,679; binary Random Forest 7,890 (Reg. Log. 7,986); 5050 Reg. Log. 7,757.

Matriz usada en los binarios (criterio propio): diabético predicho sano = 100; sano predicho diabético = 20.

## Qué detecta cada uno (Reg. Logística N=21, hold-out)
| Dataset | Diabéticos que reciben alerta | Personas alertadas | Alertas que son diabéticos |
|---|---|---|---|
| 012, solo "Diabético" | 53,6 % | 19,0 % | 39,4 % |
| 012, "Diabético" o "Pre" | 82,4 % | 40,6 % | 28,3 % |
| binary | 70,5 % | 29,6 % | 33,2 % |
| 5050, con proporciones reales | 97,7 % | 70,7 % | 19,2 % |

Son distintos puntos de corte sobre una misma capacidad: para detectar más hay que alertar más.

**La trampa del 5050:** parece detectar casi todo (97,7 %), pero con la proporción real de diabéticos (13,9 %) alertaría a 7 de cada 10 personas. Aprendió que la mitad de la población es diabética. Su accuracy sería de 42,6 % y su costo 11,74.

## Otros resultados
- Variables principales iguales en los tres: GenHlth, HighBP, BMI, Age, HighChol, DiffWalk.
- Coeficientes con el mismo patrón; el alcohol es negativo en los tres.
- Sin BMI >= 60 no cambia nada apreciable en ninguno.
- Árbol sin costos en binary: accuracy 86,3 %, pero detecta solo 16 % de los diabéticos. El problema del desbalance sigue.

## Si hubiera que rehacer el trabajo
Usar **binary** (no el 5050):
- A favor: matriz 2×2, una sola curva ROC, sin la clase pre-diabética casi imposible, regresión logística sin envoltorio uno-contra-todos.
- En contra: los pre-diabéticos quedan contados como "no diabéticos", discutible en un trabajo de tamizaje. Hay que declararlo.
- No mejora la capacidad de detección. Si observan el informe o la defensa, lo que hay que corregir es la explicación y el dominio, no el dataset.
- Consultar antes con las docentes: el avance se presentó con el 012.
- Habría que rehacer el modelado en RapidMiner (lo exige la consigna). Estas cifras de Python no sirven como resultados.

## Limitaciones del experimento
Una sola corrida por configuración; pesos de atributos calculados antes de partir (igual que en el original); MetaCost reimplementado según el código publicado de RapidMiner.

## Archivos
`scripts/kdd.py` (proceso completo), `scripts/comparar.py`. En cada carpeta: figuras 01 a 11 (EDA, pesos, curva de error, tabla, ROC, coeficientes, árbol) y `resultados.json` con todas las cifras y matrices.
