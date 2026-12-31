# Detector conjunto de guitarra y piano

El notebook `kaggle/piloto_detector_conjunto.ipynb` compara seis condiciones en
Slakh. El audio de entrada es una sola mezcla. El modelo en producción se
mantiene intacto.

## Diseño experimental

El detector recibe el espectro de la mezcla, dos estimaciones refinadas de
Demucs y las probabilidades de actividad e inicio de la versión con compuerta
de Slakh 388183090, época 12. Se alinean las entradas sobre MIDI 21–108 y se
enmascara la guitarra fuera de MIDI 40–82. Un encoder convolucional compartido
combina contexto temporal, alturas cercanas y octavas. Predice dos mapas de
ataque y dos de actividad. Guitarra y piano pueden coincidir en la misma nota.
Los mapas originales aportan información continua, por lo que el detector
puede proponer ataques que el decodificador anterior omitió.

Ambas variantes arrancan con la misma semilla, ejemplos y ventanas. La GPU 0
entrena `joint` con etiquetas de actividad e inicio. La GPU 1 entrena
`joint_clean` con una tarea adicional de reconstrucción espectral de cada
instrumento. Solo se calcula esa pérdida si hay un grupo completo de pistas
limpias con señal en el fragmento de entrenamiento. Las pistas limpias no se
usan en calibración ni en inferencia.

Se conserva el panel del piloto de finales 390711579, con fragmentos de 20 s.
Las 420 canciones de ajuste y las 80 de desarrollo pertenecen al entrenamiento
de Slakh. Se eligen umbrales por instrumento en desarrollo, primero para el
F1 de ataques y luego para la nota completa con los ataques fijos. Para cada
variante se elige una sola época para ambos instrumentos mediante la media
por instrumento de 70 % de F1 de ataques y 30 % de F1 de nota completa.
El máximo es de 20 épocas y se detiene después de cuatro sin mejora, con al
menos seis épocas. La evaluación se hace una vez sobre las 270 canciones de
validación. El conjunto de prueba queda reservado.

## Comparación

| Detector | Duración del detector | Con predictores de finalización |
| --- | --- | --- |
| Modelo anterior | baseline | baseline_offset |
| Conjunto | joint | joint_offset |
| Conjunto con supervisión limpia | joint_clean | joint_clean_offset |

En las tres condiciones con corrección se reutilizan los pesos de
guitarra de la época 4 y piano de la época 6 del piloto anterior. Se comprueba
la identidad de los archivos y del reparto de canciones. Los predictores
reciben las notas de cada detector y las mismas características y probabilidades
del modelo congelado con las que se entrenaron. Cada corrección conserva la
altura y el instante inicial de cada nota.

Para aislar el efecto del detector se compara el F1 de ataques y de nota
completa con la misma política de duración. Para aislar la ayuda de las
pistas limpias se compara `joint_clean` con `joint`. Para estudiar la duración
se compara cada detector consigo mismo antes y después de la corrección.
Los intervalos del 95 % se calculan con 5.000 remuestreos emparejados por
canción. Son descriptivos para este panel de validación ya reutilizado.
Antes de decidir si incorporar algún modelo, revisar también falsos positivos
en fragmentos sin el instrumento, coincidencias con el otro instrumento,
acordes, repeticiones, errores de duración y pedal. No hay promoción automática.

## Ejecución en Kaggle

Seleccionar dos T4 e Internet. Adjuntar Slakh2100 de alonhaviv y las salidas
de `kajachuan/mia-slakh-reanudacion-731` y
`kajachuan/mia-piloto-finales-de-guitarra-y-piano`. Las dos GPU se reparten
la preparación y la evaluación. Cada mezcla se separa una vez para todas las
condiciones. Durante el entrenamiento cada GPU entrena un detector completo.

En `joint_pilot/` se guardan los dos mejores checkpoints, sus curvas y ajustes
en JSON, el plan, `tracks.csv` con 3.240 filas, `strata.csv` y `summary.json`.
El resumen verifica los conteos históricos por canción con y sin corrección.
Si hay diferencias, se deben revisar antes de interpretar las ganancias.
Para reproducir la inferencia se necesitan también los pesos originales y los
dos predictores de finales, identificados en el plan.
