# Finales de notas de guitarra y piano

El piloto usa la versión 388183090 del entrenamiento de Slakh. El modelo
`shared_gated` de la época 12 se congela y se ejecuta con separación refinada
a partir de una sola mezcla. Las predicciones de actividad y ataques son las
mismas para las tres condiciones. El piloto no modifica el modelo de producción.

## Protocolo

* Se eligen 500 canciones sin reemplazo del conjunto de entrenamiento, con
  semilla 42 y un fragmento de 20 segundos por canción. Se usan 420 para ajustar
  los pesos y 80 para calibrar la regla y seleccionar la época. Es una división
  interna para los predictores de finalización. El modelo original ya se entrenó
  con las canciones de ese conjunto.
* La regla ajusta la duración predicha mediante un factor y una constante.
  Se prueban 49 combinaciones por instrumento, incluida la identidad. Se
  maximiza el F1 de nota completa sobre las 80 canciones.
* Cada predictor temporal puntúa posibles finales a partir de las características
  acústicas de la pista estimada, la actividad, los ataques y la posición temporal.
  Incluye el final original y contexto alrededor de la nota. Los candidatos se
  limitan al siguiente ataque de igual altura y al final del fragmento.
  El modelo puede acortar o extender la nota. La búsqueda cubre unos 1,75 s
  desde el ataque o 1,35 veces la duración estimada si es mayor.
* Se entrena con ataques emparejados uno a uno con el MIDI. Se excluyen del
  entrenamiento los intervalos truncados y los casos sin ningún final alcanzable
  dentro de la tolerancia. El objetivo por candidato combina el indicador de
  acierto (80 %) con una función gaussiana del error en unidades de tolerancia
  (20 %). La evaluación incluye todas las notas. El estado del pedal se usa
  únicamente para desglosar resultados.
* Se entrena hasta 20 épocas con AdamW, lotes de 128 notas y parada temprana
  tras cuatro épocas sin mejora desde la mejor, con un mínimo de seis épocas.
  Se recuperan los pesos con el máximo F1 completo en desarrollo.
* Se evalúan las tres condiciones en las mismas 270 canciones de validación,
  después de fijar los parámetros. Se verifica la identidad de alturas e inicios
  y se contrastan los totales de la base con la auditoría 390099339. El conjunto
  de prueba queda reservado.

## Ejecución y decisión

En Kaggle se usa `kaggle/piloto_finales_guitarra_piano.ipynb` con Internet,
dos GPU T4, Slakh2100 de alonhaviv y la salida de
`kajachuan/mia-slakh-reanudacion-731`. Las GPU preparan mitades disjuntas del
panel, entrenan un instrumento cada una y vuelven a repartirse las canciones
de validación. Cada fragmento se separa una vez para ambas pistas.

En `offset_pilot/`, `plan.json` registra las canciones y revisión. Los archivos
`guitar.pt` y `piano.pt` guardan los predictores y las reglas. Sus JSON contienen
las curvas y la selección en desarrollo. `tracks.csv`, `strata.csv` y
`summary.json` contienen los resultados finales, errores por duración y pedal,
y diferencias en puntos porcentuales con intervalos del 95 % obtenidos por
5.000 remuestreos emparejados por canción. Se usa el F1 global de los conteos
sumados. Los intervalos son descriptivos para esta validación ya reutilizada.

Por instrumento se requiere una mejora de al menos 2 puntos de F1 completo
respecto de la base y un límite inferior positivo. El predictor además debe
superar a la regla con límite inferior positivo. Si falla ese criterio solo se
propone la regla si supera la base con el margen exigido. Si la base histórica
difiere se exige revisar la comparación. No hay promoción automática de pesos.
