# Segundo piloto de guitarra y piano

La entrada sigue siendo una sola mezcla. El piloto conserva el modelo de
Slakh 388183090, los finales 390711579 y el detector conjunto estándar
390769130 (época 14). Verifica pesos, reparto y tabla histórica. El detector
y los predictores de finalización quedan congelados.

## Particiones

Se sortean 500 canciones de entrenamiento con semilla 43 después de apartar
las 500 de ajuste y desarrollo de los dos primeros módulos. El transcriptor
base de Slakh sí se entrenó en ese corpus. Se usan 420 canciones para ajustar
el verificador y 80 para elegir la época y los umbrales. Tras congelarlos se
evalúan los mismos 270 fragmentos de validación de 20 segundos. La prueba
queda reservada. El panel reutilizado sirve para comparar pilotos.

## Decisión por ataque

El umbral de propuesta es 0,35. Se emparejan una vez los candidatos de la
misma altura a 50 ms o menos, de menor a mayor distancia. Se conservan los
tiempos individuales, los candidatos sin pareja, los acordes y las
repeticiones. Por instrumento, la correspondencia uno a uno con la referencia
determina si un candidato es correcto. Las cuatro clases representan qué
propuestas del par aceptar (ninguna, guitarra, piano o ambas). No se inventan
ataques para una salida sin candidato.

Un modelo temporal ve 26 cuadros por propuesta, las características de mezcla
y estimaciones, las probabilidades del transcriptor y del detector, la altura
y la posición y confianza de los dos ataques. Se incluyen los pares donde
una sola propuesta es correcta. Se usa entropía cruzada, un máximo de 20 épocas
y parada tras cuatro sin mejora de pérdida en desarrollo, desde la sexta.
La GPU 0 enmascara seis canales de energía. La GPU 1 incluye niveles locales y
globales relativos a la mezcla antes de normalizar cada pista. Se mantienen
la inicialización y el orden de lotes. La inferencia suma la probabilidad de
ambos a la de cada instrumento, por lo que permite unísonos.

## Calibración y controles

Cada selección vuelve a calcular las duraciones y aplica los finales. Se
evalúan en desarrollo 81 combinaciones de umbrales crudos y 169 por verificador.
Se compara la cobertura de cada salida con los umbrales originales (0,65 y
0,75). Se admiten pérdidas de hasta 1,5 puntos de cobertura de ataques,
2 puntos en unísonos y 0,5 de F1 de nota, por instrumento. Entre pares
admisibles se maximiza la media de

`0,65 F1_nota + 0,35 F1_ataque − 0,12 duplicados/aciertos_del_otro − 0,02 FP_min/(20 + FP_min_original)`.

Los F1 son fracciones. Los coeficientes y tolerancias son criterios
experimentales. Si el conjunto admisible está vacío se informa el menor
incumplimiento y se marca `feasible=false`. La comparación secundaria
`matched_recall` informa el par más cercano a la cobertura original.
Las ventanas inactivas son segundos completos sin notas en un margen de
50 ms. Si hay notas fuera del rango de un instrumento, se excluye ese
fragmento de sus controles de ausencia y de sus ventanas inactivas.

## Evaluación

| Salida | Decisión antes de aplicar los finales |
| --- | --- |
| joint | Umbrales originales del detector conjunto |
| recalibrated | Sólo se recalibran los umbrales del detector |
| verified | Verificador sin energía relativa |
| energy | Verificador con energía relativa |

Las dos GPU comparten la preparación y la validación. Adjuntar a Kaggle con
Internet y T4 ×2 el dataset `alonhaviv/slakh2100` y las tres salidas de
`kajachuan` llamadas `mia-slakh-reanudacion-731`,
`mia-piloto-finales-de-guitarra-y-piano` y
`mia-detector-conjunto-de-guitarra-y-piano`.

En `verifier_pilot/` se guardan los pesos, curvas, grillas, plan y
`summary.json` con comparaciones de F1 por remuestreo pareado de canciones
(5.000 réplicas). `tracks.csv` contiene 2.160 filas y `strata.csv` incluye
unísonos, acordes, repeticiones y pedal. `scores.npz` conserva por fragmento
la clase objetivo y los puntajes para diagnóstico, sin audio ni secuencias
MIDI. Una discrepancia frente a `joint_offset` del primer piloto requiere
revisión. Ningún resultado cambia automáticamente el modelo de producción.
