# Cuarto piloto de guitarra y piano

El cuaderno usa dos T4, Internet, Slakh2100 de alonhaviv y las salidas de
los siguientes cuadernos de kajachuan. Solo lee los pesos. La inferencia
usa una mezcla por canción y los dos instrumentos estimados a partir de ella.

| Cuaderno | Versión | Uso |
|---|---:|---|
| mia-slakh-reanudacion-731 | 388183090 | Transcriptor base y referencias de evaluación |
| mia-piloto-finales-de-guitarra-y-piano | 390711579 | Predictores de finalización |
| mia-detector-conjunto-de-guitarra-y-piano | 390769130 | Detector estándar de la época 14 |
| mia-verificador-conjunto-de-guitarra-y-piano | 391173628 | Verificadores de la época 5 |
| mia-unisonos-y-repeticiones-de-guitarra-y-piano | 391197731 | Reglas anteriores y recuentos de control |

## Qué se compara

| Salida | Decisión |
|---|---|
| joint | Detector original con finales aprendidos |
| resolved_verified | Tercer piloto sin energía |
| resolved_energy | Tercer piloto con energía |
| agreement | Solo se retira una salida si los dos verificadores retiran la misma |
| reattack | Acuerdo y revisión de ataques repetidos |
| sustain | Acuerdo y extensión de finales |
| combined | Acuerdo, revisión de ataques y extensión de finales |
| selected | Decisión admisible elegida en desarrollo para cada instrumento |

Los tres primeros controles se cotejan con la versión 391197731 por
canción e instrumento. Las cuatro filas desde `agreement` hasta `combined`
permiten medir por separado los cambios, aun si la decisión elegida deja
alguno apagado. Si el ajuste elegido no incluye los tres mecanismos, el
ensayo que los activa usa la combinación activa de mayor puntuación en
desarrollo. Sus incumplimientos se muestran en `decisions.json`. Un ensayo
diagnóstico no se promueve automáticamente.

## Evidencia temporal

Se revisan propuestas de la misma altura entre 80 y 500 ms después del
último ataque aceptado. No se rescatan notas en cadena ni se interviene
si la otra salida tiene un ataque a 50 ms o menos. Para recuperar un pico
débil se requieren los dos verificadores, un pico del transcriptor base
y un aumento espectral o una caída previa de actividad. Se puede quitar
un pico débil para ambos verificadores cuando hay actividad sostenida y
faltan indicios de un ataque nuevo. Después se vuelven a estimar los finales.

La extensión combina actividad del detector y del transcriptor base con
la evolución de la frecuencia fundamental y los armónicos por altura. Se
busca continuidad desde el ataque y se toleran huecos de hasta cuatro
cuadros de actividad. Se exige una duración propuesta de al menos 140 ms
y evidencia continua hasta al menos 420 ms. Se conservan los ataques,
los inicios recortados y el límite del próximo ataque de la misma altura
o del final del fragmento. Las notas largas de evaluación duran al menos
500 ms y no tocan los bordes del recorte.

## Calibración y validación

Se preparan 80 canciones de desarrollo en partes iguales. La GPU 0 evalúa
guitarra y la GPU 1 piano sobre las 80. Cada una cruza 12 reglas de ataque
con 7 de duración, incluidas las opciones de dejar cada mecanismo apagado.
Se maximiza la suma de 50 % de F1 de nota, 20 % de cobertura de notas
largas completas, 15 % de cobertura de ataques repetidos y 15 % de F1 de
ataque. Frente a `agreement` no pueden empeorar el F1 de nota ni la
cobertura de notas largas, ni subir los errores cruzados totales o los
ataques durante la inactividad. Se admiten pérdidas de hasta 0,2 puntos
de cobertura en repeticiones y unísonos y 0,3 en notas cortas completas y
ataques generales.

Tras congelar las reglas, cada GPU procesa 135 canciones de validación
de 20 segundos. El informe conserva además los controles frente a `joint`
del tercer piloto. Se informa por separado un panel auxiliar de 80
canciones de Slakh train, 40 por GPU, excluidas del ajuste y el desarrollo
de los módulos especializados. El transcriptor base ya vio ese corpus.
No se usan estas canciones para decidir parámetros. El conjunto de prueba
sigue reservado.

Las salidas quedan en `sustain_pilot/` y `sustain_pilot/transfer/`.
Cada panel contiene el resumen, los intervalos de F1 por remuestreo de
canciones, el desglose por estrato y las propuestas con las máscaras.
En `tracks.csv`, `added`, `removed` y `extended` se comparan con
`agreement`. Los campos de pares se cuentan una sola vez por canción.
Para valorar una mejora, revisar también las notas largas que terminan
antes y después de tiempo, la cobertura de repeticiones, los duplicados
y los errores que quedaron exclusivamente en el instrumento equivocado.
