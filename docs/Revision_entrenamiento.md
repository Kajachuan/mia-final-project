# Revisión previa al entrenamiento

**Recomendación** · Usar el [piloto de Kaggle](../kaggle/piloto_cinco_pistas.ipynb) para validar el flujo modular con GPU y los archivos definitivos de Slakh. Esperar a esa verificación antes de dedicar una sesión larga a entrenar o de interpretar los resultados para la tesis.

Se revisó [mia-final-project en 9cb535c](https://github.com/Kajachuan/mia-final-project/tree/9cb535cd25ca89c0fb82bb076dd3f30eb346212a). El piloto descarga el [código corregido en c4aa30f](https://github.com/Kajachuan/mia-final-project/commit/c4aa30fd9172c544f92b85eade70639ae869319f), incluidas las pruebas de regresión.

## Qué funciona

El flujo modular ejecuta Demucs con los pesos congelados, calcula características por pista y entrena un transcriptor para voz, bajo, guitarra y piano. Batería tiene su propio modelo. La variante compartida sin compuerta permite comparar el aporte de esa rama. El código selecciona los pesos y umbrales con validación. La exportación combina las cinco pistas y conserva los canales MIDI.

La revisión encontró pesos de demostración. En el repositorio revisado no había evidencia de un entrenamiento completo sobre Slakh2100-redux. El modelo directo desde la mezcla previsto en la memoria sigue pendiente en esta versión. Comparar las dos variantes de la compuerta evalúa una parte del sistema modular. Para comparar el sistema modular con el directo habrá que usar las mismas piezas, recortes, referencias y reglas de evaluación.

## Hallazgos y cambios en el piloto

| Prioridad | Evidencia en la versión original | Cambio aplicado |
| --- | --- | --- |
| Alta | En [Vocadito v3](https://zenodo.org/records/5578807), el archivo de metadatos identifica a S9 en las grabaciones 12 y 40. La división por número ponía una en entrenamiento y otra en prueba. | Intercambiar 11 y 40 conserva 32/4/4 archivos y separa cantantes. El código controla los identificadores contra los metadatos. La prueba sigue siendo pequeña, con tres grabaciones de S29 y una de S8. |
| Alta | [El recorte](https://github.com/Kajachuan/mia-final-project/blob/9cb535cd25ca89c0fb82bb076dd3f30eb346212a/polytranscribe/prepare_mixtures.py#L48-L52) trasladaba al instante cero todos los eventos previos que seguían activos. En tres fragmentos de 20 s aparecieron dos golpes y cinco ataques de notas sostenidas en el borde. | Descartar golpes iniciados antes del fragmento. Mantener las notas sostenidas como activas y excluir su ataque de las etiquetas. Para el F1 de notas se mantiene el intervalo limitado al recorte, con inicio de referencia en cero. La comparación futura debe respetar esa convención. |
| Alta | [El decodificador](https://github.com/Kajachuan/mia-final-project/blob/9cb535cd25ca89c0fb82bb076dd3f30eb346212a/polytranscribe/metrics.py#L41-L70) podía dividir varias veces la misma región de ataque y descartar trozos cortos. Una activación continua de 40 cuadros con un ataque ancho perdió ocho cuadros. | Usar el máximo de cada región de ataque y exigir la duración mínima a ambos lados del corte. La prueba conserva los 40 cuadros. |
| Media | [Las ventanas](https://github.com/Kajachuan/mia-final-project/blob/9cb535cd25ca89c0fb82bb076dd3f30eb346212a/polytranscribe/train.py#L45-L72) de 20 s aportan 1.723 cuadros útiles y 69 de relleno. La pérdida contaba el relleno como silencio. | Excluir los cuadros de relleno de la pérdida de activación y ataque. Los ceros siguen formando parte de la entrada a la red. |
| Media | Dos pasadas de Demucs con distintas semillas dieron señales diferentes. En batería, pausar tras un lote y reanudar produjo una diferencia máxima absoluta de 0,00859233 en los pesos frente a la corrida continua en CPU. | Desactivar el desplazamiento aleatorio de Demucs y guardar audio intermedio en coma flotante. Separar el generador del cargador de datos del usado por el modelo. La comparación de batería pasó a una diferencia de 0 en CPU. |
| Media | Un NPZ truncado produjo una excepción y podía impedir reanudar la preparación. Al retomar una variante ya terminada en otro directorio podía faltar su último estado en la nueva salida. | Validar y regenerar archivos incompletos durante la preparación, conservar estados al pasar de sesión y comprobar las etiquetas antes de entrenar. Usar caché de mezclas versión 3 y estados de entrenamiento versión 3. |

## Primera ejecución en Kaggle

La primera ejecución del piloto llegó a la etapa de preparación con una Tesla T4 y PyTorch 2.11.0. La ruta MIDI de los metadatos ya contenía el nombre de la pieza. El lector buscó `Track01876/Track01876/MIDI/S02.mid` y se detuvo antes de entrenar. La corrección admite las rutas con y sin el prefijo de la pieza, verifica las anotaciones antes de ejecutar Demucs y evita recorrer las carpetas de cada fuente para seleccionar las piezas de Slakh2100-redux. Se debe regenerar la caché de mezclas. El notebook actualizado incluye una prueba de regresión para esta ruta.

## Alcance de las pruebas

- **Pruebas automatizadas** · 25 aprobadas en el código original y 35 tras corregir las rutas de Slakh.
- **Datos** · Se verificó la descarga de Vocadito con la suma de control del proyecto. Se leyeron 40 grabaciones emparejadas con anotaciones A1 y 2.237 notas, todas dentro del rango configurado. Para las mezclas instrumentales se extrajeron tres piezas de [BabySlakh](https://zenodo.org/records/4603844) con sus MIDI. Se asignaron 00006, 00009 y 00016 a entrenamiento, validación y prueba solo para verificar el funcionamiento. Son particiones locales de prueba.
- **Prueba funcional con audio real** · Se prepararon fragmentos instrumentales de 20 s y una voz por partición con acompañamiento. Se usaron las voces 20, 35 y 40 en la versión inicial, y 20, 35 y 11 en la versión corregida. Se ejecutaron Demucs real, las características, una época reducida de cada variante, el guardado, la reanudación de batería y la generación de un MIDI con cinco pistas más tempo. Los dos ensayos usan distintas voces de prueba y no sirven para comparar precisión.
- **Notebook** · Antes de integrar las correcciones se verificó el parche en una copia limpia. Al incorporarlo al repositorio se reemplazó esa celda por la descarga de la revisión corregida. Se ejecutaron los controles y las celdas de entrenamiento y exportación en CPU con rutas locales, las cachés reales reducidas a tres piezas y tres voces y un lote por instrumento con altura. Las tres variantes terminaron con pérdida finita, sin calcular métricas de prueba. Se leyó el MIDI generado y se verificaron los nombres de las cinco pistas.
- **Límite** · El equipo usó PyTorch 2.14.1 en CPU. Las pruebas locales con muestras reducidas no miden el rendimiento en el conjunto completo de Slakh2100-redux. La igualdad observada al reanudar en CPU no garantiza reproducibilidad bit a bit en GPU.

## Cómo decidir si ampliar la corrida

1. Importar el notebook en Kaggle, activar GPU e Internet y adjuntar [alonhaviv/slakh2100](https://www.kaggle.com/datasets/alonhaviv/slakh2100). Para la primera ejecución dejar vacía la salida anterior.
2. El piloto propone 20 piezas de 20 s, 40 voces, una época y cinco lotes por cada instrumento con altura. Batería recorre sus ventanas una vez. Los informes usan validación y dejan el conjunto de prueba reservado.
3. Revisar en `control_datos.json` cuántos fragmentos tienen notas por instrumento. Comprobar pérdida finita, los tres estados completos, los pesos y el archivo `runs_five/demo/five_stems.mid`. Escuchar una muestra y revisar especialmente el piano y los ataques repetidos. Un archivo MIDI válido verifica el formato, sin garantizar precisión musical.
4. Registrar consumo de GPU, duración de la preparación y tiempo por época. Antes de ampliar el experimento, fijar las particiones, la selección de piezas y las reglas para los bordes del recorte. Al cambiar la selección, iniciar una sesión limpia y regenerar las cachés. Para continuar el mismo piloto, conservar la salida y configurar `PREVIOUS_OUTPUT` con su ruta.
