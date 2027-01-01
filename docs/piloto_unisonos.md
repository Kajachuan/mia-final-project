# Tercer piloto de guitarra y piano

El objetivo es reducir las notas que se copian de un instrumento al otro
conservando los unísonos reales y las repeticiones. La inferencia recibe
una sola mezcla. Los pesos se mantienen congelados. El piloto no tiene
optimizador ni etapa de ajuste de pesos.

## Entradas y reparto

Usar Internet, dos T4, el dataset `alonhaviv/slakh2100` y las siguientes
salidas de Kaggle del usuario `kajachuan`.

| Cuaderno | Ejecución | Peso |
|---|---:|---|
| mia-slakh-reanudacion-731 | 388183090 | Modelo con compuerta de la época 12 |
| mia-piloto-finales-de-guitarra-y-piano | 390711579 | Finales de guitarra y piano |
| mia-detector-conjunto-de-guitarra-y-piano | 390769130 | Detector estándar de la época 14 |
| mia-verificador-conjunto-de-guitarra-y-piano | 391173628 | Dos verificadores de la época 5 |

Se verifican el plan y los archivos históricos antes de procesar audio.
Cada GPU prepara 40 de las 80 canciones de desarrollo del piloto anterior.
La GPU 0 calibra el verificador sin energía y la GPU 1 el verificador con
energía, ambas sobre el desarrollo completo. Tras congelar las decisiones
cada GPU valida 135 de los mismos fragmentos de 20 s. Las 420 canciones de
ajuste quedan fuera de las tres etapas. Se mantiene reservada la prueba.
El panel de validación reutilizado permite comparar pilotos y no es una
estimación independiente del rendimiento final.

## Decisión y calibración

Se emparejan propuestas únicas de la misma altura a una distancia de hasta
50 ms. Si ambas superan sus filtros, la doble aceptación exige que la clase
compartida del verificador alcance un mínimo explícito. En caso contrario
gana la salida con mayor probabilidad marginal más el apoyo de repetición.
Los empates se resuelven por confianza del detector y después por orden
fijo. Una propuesta ausente nunca se agrega. Los picos del primer cuadro
conservan el filtro original antes de resolver conflictos.

Una repetición recibe apoyo si el detector había superado su umbral para
ese mismo instrumento y altura más de 50 ms y hasta 500 ms antes. El apoyo
puede recuperar un ataque marginal y desempatar una disputa, sin eludir el
mínimo de unísono. Los finales se vuelven a calcular tras cada decisión.

Cada verificador evalúa 72 reglas. Se cruzan seis mínimos de probabilidad
compartida, dos bonificaciones y seis filtros iniciales. Uno conserva los
ataques del detector como candidatos y cinco usan los umbrales marginales
del segundo piloto con distintos incrementos. Se comparan las tasas de
cada instrumento con el detector original con finales.

- No se permite aumentar los duplicados cruzados, ni en cantidad ni por
  aciertos de la otra salida, ni los falsos ataques por minuto inactivo.
- Se admiten pérdidas de hasta 1,5 puntos de cobertura de ataque, 1 de
  repeticiones, 2 de unísonos por salida, 2 de pares de unísono acertados
  por ambas salidas y 0,5 de F1 de nota completa.
- Se elige la mejor puntuación del segundo piloto entre las reglas
  admisibles. Si ninguna cumple, se mantiene `joint` como referencia y se
  mide la regla con mayor puntuación solo como diagnóstico. La decisión
  de desarrollo se guarda antes de procesar validación.

## Lectura de las salidas

En `unison_pilot/` quedan el plan, las grillas, las decisiones congeladas
y el informe. Los siete casos usan los mismos finales. Se reproducen
`joint`, `verified` y `energy` del piloto 391173628. Para cada verificador
se compara la regla elegida con apoyo de repetición (`resolved_*`) y sin
él (`gate_*`), conservando los demás parámetros. Esta última comparación
aísla el efecto del apoyo, sin volver a calibrar.

`tracks.csv` tiene 3.780 filas. Los campos `paired_refs` y `paired_hits`
se repiten en las dos salidas y se suman una sola vez. `start_refs` y
`start_hits` separan el inicio de los recortes. `scores.npz` guarda las
cuatro probabilidades, las propuestas y las máscaras de selección por
fragmento. `summary.json` informa los controles de desarrollo y validación,
las diferencias históricas y los intervalos de F1 por remuestreo pareado
de canciones. `eligible` exige reproducción histórica y cumplimiento en
ambos paneles. Ningún resultado cambia automáticamente el modelo en uso.
