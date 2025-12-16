# Predicción de Retrasos de Vuelos
# Descripción del proyecto

Predicción de Retrasos de Vuelos es un proyecto cuyo objetivo es estimar si un vuelo será puntual o sufrirá un retraso antes de su despegue, utilizando datos históricos de vuelos. A partir de información como aerolínea, aeropuerto de origen y destino, fecha y hora de salida y distancia del vuelo, el sistema genera una predicción que permite anticiparse a posibles problemas operativos.

Los retrasos aéreos afectan a pasajeros, aerolíneas y aeropuertos, generando insatisfacción, costos adicionales y dificultades logísticas. Este proyecto busca ofrecer una solución predictiva que ayude a mejorar la planificación y la toma de decisiones, desarrollándose como un producto mínimo viable que integra ciencia de datos, Back-End y Front-End.

# Objetivo general

Desarrollar un sistema que reciba información de un vuelo y devuelva si probablemente será puntual o retrasado, junto con la probabilidad asociada a dicha predicción.

# Alcance del proyecto

El proyecto se enfoca en una clasificación binaria de vuelos:

Puntual

Retrasado

Se prioriza un enfoque simple, claro y funcional, adecuado para un MVP académico y demostrativo.

# Arquitectura del sistema

La solución está compuesta por tres áreas principales que trabajan de forma integrada:

Data Science

Back-End

Front-End

Cada área cumple un rol específico dentro del flujo general del sistema.

# Área de Data Science
# Descripción
El área de Data Science es responsable del análisis de datos históricos de vuelos y del desarrollo del modelo predictivo. Se utilizan técnicas de exploración y limpieza de datos para garantizar la calidad de la información y se crean variables relevantes que permiten capturar patrones asociados a los retrasos.

Con estos datos se entrena un modelo de clasificación supervisada que aprende a distinguir entre vuelos puntuales y retrasados.

# Objetivo

Construir un modelo predictivo confiable, ligero y fácil de integrar con el Back-End.

# Actividades principales

Selección y documentación del dataset.

Exploración y limpieza de datos.

Creación de variables relevantes.

Entrenamiento del modelo predictivo.

Evaluación del desempeño del modelo.

Exportación del modelo entrenado.

# Entregables

Notebook con análisis exploratorio y modelado.

Modelo predictivo serializado.

Documentación del proceso de predicción.
