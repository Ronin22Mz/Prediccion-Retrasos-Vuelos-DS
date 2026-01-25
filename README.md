# FlightOnTime - Predicción de Retrasos de Vuelos (Data Science) ✈️

### **Equipo: H12-25-L-Equipo 38**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.2-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completado-success?style=for-the-badge)
![Hackathon](https://img.shields.io/badge/Oracle_ONE%20%7C%20_Alura-Hackathon_2025-blueviolet?style=for-the-badge&logo=oracle&logoColor=white)

## 📋 Tabla de Contenidos
- [1. Descripción del Proyecto](#1-descripción-del-proyecto)
- [2. Estructura del Repositorio](#2-estructura-del-repositorio)
- [3. Metodología y Flujo de Trabajo](#3-metodología-y-flujo-de-trabajo)
- [4. Instalación](#4-instalación)
- [5. Guía de Uso y Consumo del Modelo](#5-guía-de-uso-y-consumo-del-modelo)
- [6. Resultados Clave](#6-resultados-clave)
- [7. Documentación Técnica](#7-documentación-técnica)
- [8. Equipo de Desarrollo (Data Science)](#8-equipo-de-desarrollo-data-science)
- [9. Reconocimientos y Créditos](#9-reconocimientos-y-créditos)

## 1. Descripción del Proyecto

### 🎯 Problema de Negocio a Resolver
El proyecto **FlightOnTime** aborda un desafío crítico en la industria aeronáutica: la **predicción temprana de retrasos en vuelos comerciales**. Los retrasos generan:

- **Insatisfacción de pasajeros**: Conexiones perdidas y planes de viaje interrumpidos
- **Costos operativos elevados**: Multas, compensaciones y combustible adicional
- **Ineficiencias logísticas**: Sobrecarga en aeropuertos y reprogramación de tripulaciones

### 💡 Solución Propuesta
Sistema predictivo de **Machine Learning** que estima la probabilidad de retraso >15 minutos en la salida de vuelos, utilizando exclusivamente información disponible al momento de la reserva o despacho.

**Características clave**:
- **Dataset procesado**: 3 millones de registros de vuelos comerciales de EE.UU. (2019-2023)
- **Modelo productivo**: Random Forest Classifier con 61% de accuracy balanceada
- **API REST**: Servicio de inferencia con FastAPI para integración externa
- **Arquitectura**: Pipeline completo ETL --> EDA --> Modelado --> Deploy

**Variables de entrada del modelo**:
- **Temporales**: Mes, día de la semana, hora de salida/llegada programada | (`FL_DATE`, `CRS_DEP_TIME`, `CRS_ARR_TIME`)
- **Geográficas**: Aeropuerto de origen/destino (códigos IATA) | (`ORIGIN`, `DEST`)
- **Operacionales**: Aerolínea, distancia del vuelo, tiempo estimado | (`AIRLINE`, `DISTANCE`, `CRS_ELAPSED_TIME`)

### 🚀 Contexto del Hackathon
Este proyecto fue desarrollado durante el **Hackathon Oracle ONE | Alura** en colaboración con **No Country**, como parte del programa **Oracle Next Education**. El objetivo era crear un MVP funcional que demuestre el ciclo completo de un proyecto de Data Science profesional: desde la ingeniería de datos hasta el despliegue de una API funcional.

## 2. Estructura del Repositorio

```
Prediccion-Retrasos-Vuelos-DS/
│
├── DataSet/
│   ├── vuelo.csv              # Dataset original (586 MB, 3M registros)
│   └── vuelos_etl_limpio.csv  # Dataset procesado (535 MB, 26 columnas)
│
├── EDA/
│   └── FlightOnTime_I_EDA.ipynb  # Análisis Exploratorio completo
│
├── ETL/
│   ├── ETL_Borradores/        # Propuestas evolutivas del ETL
│   │   ├── ETLFLIGHTS.ipynb
│   │   ├── ETL_Antonio_Perez_FlightOnTime.ipynb
│   │   └── FlightOnTime_I_ETL_Miguel.ipynb
│   │
│   └── ETL_Final/             # Versión definitiva del proceso ETL
│       └── ETL_Harol.ipynb
│
├── Modelos/
│   ├── LogisticRegression/LogisticRegression_Final/
│   │   ├── ANTONIO_main.py             
│   │   ├── Logistic_Regression_ANTONIO.ipynb
│   │   ├── Modelo_LR.py
│   │   ├── Modelo_LR.pkl                # Modelo Logistic Regression
│   │   └── modelo_reg_log_ANTONIO.pkl
│   │
│   ├── RandomForestClassifier/RandomForestClassifier_Final/
│   │   ├── Modelo_RandomForest_FlightOnTime.ipynb
│   │   ├── encoder_vuelos_rf.joblib     # Encoder para variables categóricas
│   │   ├── metadata_modelo.json         # Metadatos del modelo
│   │   ├── modelo_randomforest.flightontime.py
│   │   └── modelo_vuelos_rf.joblib      # Modelo Random Forest serializado
│   │
│   └── undersampling_data/
│       ├── undersampling.py
│       └── undersampling.csv            # Dataset balanceado para entrenamiento
│
├── api/
│   └── app.py                           # API FastAPI completa
|
├── requirements.txt                     # Dependencias principales
└── README.md                            # Este archivo
```

### 📁 Explicación de la Estructura

| Carpeta | Propósito | Contenido Destacado |
|---------|-----------|---------------------|
| **DataSet** | Almacenamiento de datos crudos y procesados | `vuelo.csv` (original), `vuelos_etl_limpio.csv` (procesado) |
| **EDA** | Análisis exploratorio de datos | Notebook completo con visualizaciones y hallazgos |
| **ETL** | Procesamiento y limpieza de datos | Versiones evolutivas y final del pipeline ETL |
| **Modelos** | Desarrollo y entrenamiento de modelos | Random Forest (productivo) y Logistic Regression |
| **API** | Servicio de inferencia | FastAPI con endpoints de predicción |

</br>

> **Nota sobre ETL_Borradores**: Contiene propuestas individuales de cada miembro del equipo, documentando el proceso evolutivo de diseño del pipeline ETL antes de la seleccion final.

## 3. Metodología y Flujo de Trabajo

```mermaid
graph TB

    %% =======================
    %% 1. Selección de Dataset
    %% =======================
    subgraph Seleccion_de_Dataset
        A[(Dataset Original<br/>**3M** registros<br/>**586 MB**)]
        A -->|Descarga| B[vuelo.csv]
    end

    %% =======================
    %% 2. Preprocesamiento / ETL
    %% =======================
    subgraph Preprocesamiento_ETL
        C[**Extracción**]
        C --> D[**Transformación:**<br/>Limpieza<br/>Normalización<br/>Optimización de memoria]
        D --> E[**Carga:**<br/>Almacenamiento de dataset<br/>pre-procesado] 
        E --> F[vuelos_etl_limpio.csv<br/>**535 MB**]
    end

    B --> Preprocesamiento_ETL

    %% =======================
    %% 3. Análisis Exploratorio
    %% =======================
    subgraph Analisis_Exploratorio
        G[Validación de calidad]
        G --> H[Análisis de correlaciones<br/>Desbalance 4.7:1]
        H --> I[Insights de negocio<br/>Patrones<br/>horarios y geográficos]
    end
    F --> Analisis_Exploratorio
    %% =======================
    %% 4. Modelado ML
    %% =======================
    subgraph Modelado_ML
        J[Feature Engineering<br/>Variables temporales]
        J --> K[Undersampling<br/>Balanceo **50/50**]
        K --> L[Train/Test Split<br/>**80/20**]
        L --> M{Entrenamiento}
        M --> N[Random Forest<br/>200 árboles · depth=15]
        M --> O[Logistic Regression]
        N --> P[Evaluación<br/>Accuracy = **62.4%**]
        P -->|Exportar Modelo| Q[Artefactos del modelo:<br/>**modelo_vuelos_rf.joblib**<br/>**encoder_vuelos_rf.joblib**<br/>**metadata_modelo.json**]
    end
    I --> Modelado_ML
    %% =======================
    %% 5. Persistencia y Serving
    %% =======================
    subgraph API
        R[Servicio de Inferencia<br/>FastAPI · POST /predict]
        R --> S[Respuesta JSON<br/>Predicción + Probabilidad]
    end
    Q --> API

    %% =======================
    %% 6. Integración Externa
    %% =======================
    subgraph Integracion_Backend
        T[Backend Java / Spring<br/>Equipo externo]
        T -.-> U[Aplicación Web<br/>Alertas y notificaciones]
    end
    S -.->|Contrato de datos| Integracion_Backend
    %% =======================
    %% Estilos de énfasis
    %% =======================
    style A stroke:#d33,stroke-width:2px
    style F stroke:#d33,stroke-width:2px
    style J stroke:#d33,stroke-width:2px
    style Q stroke:#d33,stroke-width:2px
    style S stroke:#d33,stroke-width:2px
```

## 4. Instalación
### Prerequisitos
- Python 3.10 o superior
- 8GB RAM mínimo (16 GB recomendado para trabajar con el dataset completo)
- Google Colab (recomendado) o Jupyter Notebook

### Opción A: Instalación Local
```bash
# Clonar el repositorio
git clone https://github.com/Ronin22Mz/Prediccion-Retrasos-Vuelos-DS.git
cd Prediccion-Retrasos-Vuelos-DS
```

#### Crear y activar entorno virtual (recomendado)
**Windows (Terminal)**

```bash
python -m venv .venv
.venv\Scripts\activate    # Activacion del entorno
```

**Mac / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate # Activacion del entorno
```
> `.venv` es el nombre sugerido de la carpeta creada, pero puede modificarse.

#### Instalar dependencias (Para evitar errores de version)
```bash
pip install -r requirements.txt
```
#### Dependencias Críticas
```txt
pandas==2.2.2
numpy==2.0.2
scikit-learn==1.6.1
seaborn==0.13.2
matplotlib>=3.7.0
fastapi>=0.100.0
uvicorn[standard]>=0.23.0
pydantic>=2.0.0
joblib>=1.3.0
```
#### Desactivar entorno
```bash
deactivate
```

### Opción B: Google Colab (Recomendado)
Esta opción evita problemas de memoria y configuración local.

#### 1. Abrir notebooks desde GitHub en Colab

* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/Ronin22Mz/Prediccion-Retrasos-Vuelos-DS/blob/main/ETL/ETL_Final/ETL_Harol.ipynb) **ETL:** [ETL_Harol.ipynb](ETL/ETL_Final/ETL_Harol.ipynb)

* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/Ronin22Mz/Prediccion-Retrasos-Vuelos-DS/blob/main/EDA/FlightOnTime_I_EDA.ipynb) **EDA:** [FlightOnTime_I_EDA.ipynb](EDA/FlightOnTime_I_EDA.ipynb)

* [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/Ronin22Mz/Prediccion-Retrasos-Vuelos-DS/blob/main/Modelos/RandomForestClassifier/RandomForestClassifier_Final/Modelo_RandomForest_FlightOnTime_v2.ipynb) **Modelado:** [Modelo_RandomForest_FlightOnTime.ipynb](Modelos/RandomForestClassifier/RandomForestClassifier_Final/Modelo_RandomForest_FlightOnTime_v2.ipynb)

> 📝 **Alternativa manual**  
> Si el botón ![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg) no está disponible:
> 1. Descarga el archivo `.ipynb` desde GitHub  
> 2. Abre Google Colab  
> 3. Selecciona **File → Upload notebook** y carga el archivo descargado

#### 2. Dataset
El dataset original **no se descarga automáticamente** para evitar problemas de tamaño.
Opciones disponibles:

* 📌 **Dataset original completo**: disponible en la sección [Documentación Técnica](#7-documentación-técnica)
* 📌 **Dataset ya procesado**: disponible directamente en este repositorio

#### 3. Cargar dataset desde GitHub (recomendado para Colab)
1. Ir a la carpeta `DataSet/`
2. Seleccionar uno de los archivos:
   * `vuelo.csv` (dataset original)
   * `vuelos_etl_limpio.csv` (dataset procesado)
3. Hacer clic en **RAW**
4. Copiar la URL (debe comenzar con `https://media.githubusercontent.com/...`)
5. Reemplazar la URL en el notebook:

```python
import pandas as pd

url = "https://media.githubusercontent.com/..."
df = pd.read_csv(url)
```
Esto permite trabajar directamente desde Colab **sin subir archivos manualmente**.

## 5. Guía de Uso y Consumo del Modelo

Esta sección describe **cómo interactuar con el proyecto según el objetivo del usuario**, desde exploración de datos hasta consumo del modelo entrenado.

### 🧪 Escenario 1: Exploración y entendimiento del problema (EDA)
**Objetivo**: comprender el dataset, su calidad y los patrones de retraso.
1. Abrir el notebook de EDA:

   * [`EDA/FlightOnTime_I_EDA.ipynb`](EDA/FlightOnTime_I_EDA.ipynb)

2. Ejecutar el notebook en orden:
   * Análisis de distribución de retrasos
   * Identificación del desbalance de clases (≈ 4.7:1)
   * Patrones temporales (hora, día, mes)
   * Patrones geográficos (origen/destino)

📌 **Resultado esperado**:
* Comprensión clara del problema
* Justificación del enfoque de clasificación binaria
* Identificación de variables relevantes para el modelo

### 🔧 Escenario 2: Reproducción del pipeline ETL

**Objetivo**: entender y/o reproducir el proceso de limpieza y preparación de datos.

1. Abrir el notebook de ETL final:

   * [`ETL/ETL_Final/ETL_Harol.ipynb`](ETL/ETL_Final/ETL_Harol.ipynb)

2. Ejecutar el pipeline completo:

   * Limpieza de columnas irrelevantes
   * Normalización de formatos
   * Creación de variables temporales
   * Optimización de memoria

📌 **Resultado esperado**:

* Generación del archivo:

  ```
  DataSet/vuelos_etl_limpio.csv
  ```
* Dataset listo para EDA y modelado

### 🤖 Escenario 3: Entrenamiento y evaluación del modelo

**Objetivo**: entrenar el modelo predictivo y evaluar su desempeño.

1. Abrir el notebook de modelado:

   * [`Modelos/RandomForestClassifier/RandomForestClassifier_Final/Modelo_RandomForest_FlightOnTime_v2.ipynb`](Modelos/RandomForestClassifier/RandomForestClassifier_Final/Modelo_RandomForest_FlightOnTime_v2.ipynb)

2. Flujo principal del notebook:

   * Carga del dataset procesado
   * Balanceo de clases mediante *undersampling*
   * División train/test (80/20)
   * Entrenamiento del modelo Random Forest
   * Evaluación con métricas estándar

📌 **Resultado esperado**:

* Modelo entrenado con métricas balanceadas
* Comparación con Logistic Regression como referencia
* Selección del modelo final

### 💾 Escenario 4: Uso del modelo entrenado (inferencia)

**Objetivo**: utilizar el modelo ya entrenado sin reentrenar.

Los artefactos finales se encuentran en:

```
Modelos/RandomForestClassifier/RandomForestClassifier_Final/
├── modelo_vuelos_rf.joblib
├── encoder_vuelos_rf.joblib
└── metadata_modelo.json
```

Ejemplo de carga del modelo en Python:

```python
import joblib

modelo = joblib.load("modelo_vuelos_rf.joblib")
encoder = joblib.load("encoder_vuelos_rf.joblib")
```

📌 Estos archivos están pensados para:

* consumo desde notebooks
* integración con una API externa
* despliegue en servicios de inferencia

### 🌐 Escenario 5: Ejecutar la API (referencia)
Esta sección documenta **cómo consumir el modelo entrenado a través de una API REST**, permitiendo su integración con sistemas externos (Back-End, dashboards o aplicaciones web).

> ⚠️ Nota de alcance:
> Este repositorio es DS-only.
> La API se incluye como referencia funcional para demostrar el consumo del modelo, pero su operación en producción depende de un servicio externo.

#### Ejecución local de la API
Desde la raíz del repositorio:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Una vez levantada, la API queda disponible en:
```
http://localhost:8000
```

Documentación interactiva (Swagger):
```
http://localhost:8000/docs
```

#### Endpoint principal - `/predict`
**Método:** `POST`
**Descripción:** Devuelve la predicción de retraso y su probabilidad asociada, a partir de información conocida **antes del despegue**.

#### Request (JSON)
**Entrada**
```json
{
  "aerolinea": "AZ",
  "origen": "GIG",
  "destino": "GRU",
  "fecha_partida": "2025-11-10T14:30:00",
  "distancia_km": 350
}
```

#### Response esperado (JSON)
**Salida**
```json
{
  "prevision": "Retrasado",
  "probabilidad": 0.78
}
```
Este contrato permite desacoplar el trabajo de **Data Science** del **Back-End**, facilitando integración y escalabilidad.


#### Interpretación de la respuesta

* `prediction = 1` → Vuelo clasificado como **RETRASADO**
* `prediction = 0` → Vuelo clasificado como **PUNTUAL**
* `probability` → Nivel de confianza del modelo (0 a 1)

📌 En este ejemplo:

* **67.32%** de probabilidad de que el vuelo sufra un retraso >15 minutos

### 🧪 Ejemplo de consumo vía `curl`

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MONTH": 12,
    "DAY_OF_WEEK": 4,
    "ORIGIN": "ATL",
    "DEST": "LAX",
    "AIRLINE_CODE": "DL",
    "CRS_DEP_TIME": "18:30",
    "CRS_ARR_TIME": "21:45",
    "DISTANCE": 2475.5,
    "CRS_ELAPSED_TIME": 315
  }'
```

## 6. Resultados Clave

### 📊 Comparación de Modelos

| Modelo | Accuracy | Precision | Recall | F1-Score | Tiempo Entrenamiento |
|--------|----------|-----------|--------|----------|---------------------|
| **Random Forest** ⭐ | **63%** | **63%** | **62%** | **62%** | ~5 min |
| Logistic Regression (Data Leakage) | 68% | 69% | 64% | 66% | ~7 min |

**Decisión**: Random Forest seleccionado como modelo productivo por mejor balance precision-recall y capacidad de capturar relaciones no lineales.

### 🎯 Métricas de Negocio
| Métrica                     | Valor    | Interpretación                  |
|:----------------------------|---------:|:--------------------------------|
| Tasa de Puntualidad         | 80.2%    | 8 de cada 10 vuelos a tiempo    |
| Tasa de Retrasos            | 17.2%    | ~517,000 vuelos retrasados      |
| Tasa de Cancelación         | 2.6%     | ~78,000 vuelos cancelados       |
| Retraso Promedio            | 69 min   | Impacto significativo p/usuario |
| Desbalance de Clases        | 4.7:1    | Requirió técnicas de balanceo   |

### 🔍 Insights Operacionales Críticos

1. **Variables más importantes**:
   - `CRS_DEP_HOUR` (28.5%) - Hora programada de salida
   - `CRS_ARR_HOUR` (21.6%) - Hora programada de llegada
   - `MONTH` (15.2%) - Estacionalidad

2. **Hallazgos de negocio**:
   - **73%** de retrasos son causados por factores controlables (late aircraft + carrier)
   - **JetBlue Airways**: 25.5% tasa de retrasos (líder negativo)
   - **Horario crítico**: 18:00-24:00 con >20% de retrasos (efecto cascada)
   - **Año atípico**: 2020 (COVID-19) requirió exclusión del entrenamiento

## 7. Documentación Técnica

### 📚 Recursos Disponibles

| Documento | Descripción | Ubicación |
|-----------|-------------|-----------|
| **Entregable_Data.pdf** | Documentación técnica completa (60 páginas) | [Ver PDF](https://github.com/user-attachments/files/24847419/Entregable.Data.1.pdf) |
| **README.md** | Guía rápida de inicio (este archivo) | Raíz del repositorio |
| **Notebooks comentados** | Código fuente con explicaciones inline | Carpetas `ETL/`, `EDA/`, `Modelos/` |

### 🔗 Enlaces Externos
- **Dataset original**: [Kaggle - Flight Delay and Cancellation Dataset (2019-2023)](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023/data)
- **Documentación scikit-learn**: [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- **FastAPI Docs**: [Documentación oficial](https://fastapi.tiangolo.com/)

### ⚠️ Limitaciones Conocidas

| Categoría | Limitación | Impacto |
|-----------|------------|---------|
| **Cobertura geográfica** | Solo vuelos domésticos EE.UU. | No aplicable a vuelos internacionales |
| **Variables ausentes** | Sin datos de clima en tiempo real | Pérdida de precisión en eventos climáticos |
| **Generalización** | Modelo entrenado con códigos 2019-2023 | Nuevas aerolíneas/aeropuertos requieren reentrenamiento |
| **Threshold fijo** | Umbral de 15 min no configurable | No adapta a diferentes definiciones de "retraso" |

## 8. Equipo de Desarrollo (Data Science)

### 🤝 Contribuidores - H12-25-L-Equipo 38

<table>
    <tr>
      <td align="center">
      <img src="https://github.com/user-attachments/assets/43d09c86-ee04-48ee-89c5-e0956e90e556" width="125">
      </td>  
      <td align="center">
      <img src="https://avatars.githubusercontent.com/u/196855177?s=96&v=4" width="125">
      </td> 
      <td align="center">
      <img width="125" alt="Nicole Broca" src="https://github.com/user-attachments/assets/7f0e4dd7-9550-4cd6-99a2-40620d8b4113" />    
      </td> 
      <td align="center">
      <img width="125" alt="Joel" src="https://github.com/user-attachments/assets/92365d21-0004-4e6f-a7f2-86c3c188f01e" />
      </td> 
      <td align="center">
      <img src="https://github.com/user-attachments/assets/678cbb7f-46a1-4e2d-8f02-dbfeb6bfa76e" width="125"/>
      </td>
    </tr>
    <tr>
      <td align="center">
      <strong><a href="https://github.com/Ronin22Mz">Harol Benjamin Medina</a></strong>
      </td> 
      <td align="center">
      <strong><a href="https://github.com/MigXDev">Miguel Ángel Ajhuacho</a></strong>
      </td> 
      <td align="center">
      <strong><a href="https://github.com/NicoleBroca">Nicole Broca Hernández</a></strong>
      </td> 
      <td align="center">
      <strong><a href="https://github.com/Just-Joelz">Joel Hernández</a></strong>
      </td> 
      <td align="center">
      <strong><a href="https://github.com/Malcuthrad">Antonio Pérez Sandoval</a></strong>
      </td> 
    </tr>  
    <tr>
      <td align="center">
      <em>Data Engineer</em>
      </td> 
      <td align="center">
      <em>Data Scientist</em>
      </td> 
      <td align="center">
      <em>Data Scientist</em>
      </td> 
      <td align="center">
      <em>Data Scientist</em>
      </td> 
      <td align="center">
      <em>Data Engineer</em>
      </td> 
    </tr>
    <tr>
      <td align="center">
      <a href="https://www.linkedin.com/in/harol-progra-hacking/">LinkedIn</a>
      </td> 
      <td align="center">
      <a href="https://www.linkedin.com/in/ctrl-z--migue-ajh/">LinkedIn</a>
      </td> 
      <td align="center">
      <a href="https://www.linkedin.com/in/nicole-broca/">LinkedIn</a>
      </td> 
      <td align="center">
      <a href="https://www.linkedin.com/in/joel-hdz-robledo/">LinkedIn</a>
      </td> 
      <td align="center">
      <a href="https://www.linkedin.com/in/antonio-perez-sandoval/">LinkedIn</a>
      </td> 
    </tr>
</table>

---
## 9. Reconocimientos y Créditos

Este proyecto fue posible gracias al apoyo y los recursos brindados por las siguientes organizaciones y comunidades:
* **Oracle ONE Education** y **Alura Latam**
  Por la oportunidad de formación, el marco del desafío y el acompañamiento educativo.
* **No Country**
  Por la organización del hackathon, la coordinación de equipos y la mentoría durante el desarrollo del proyecto.
* **Kaggle**
  Por proveer datasets abiertos de alta calidad que permiten el desarrollo de proyectos reales de Data Science.
* **Comunidad Open Source de Data Science**
  Por las librerías, herramientas y documentación que hicieron posible el pipeline completo del proyecto.
* **Mentores**
  Por las devoluciones técnicas y la guía estratégica a lo largo del proceso.

### 📅 Contexto del Proyecto
**Hackathon Oracle ONE | Alura 2025** - Fecha de entrega: 26 de enero de 2026

## 🏆 Logros y Resultados del Equipo
Durante el desarrollo de **FlightOnTime**, el equipo alcanzó los siguientes hitos:
1. **Procesamiento a escala**
   Manejo eficiente de más de **3 millones de registros** con recursos computacionales limitados.
2. **Balanceo efectivo de clases**
   Corrección del desbalance mediante técnicas de undersampling sin introducir sobreajuste.
3. **Pipeline end-to-end funcional**
   Integración completa desde **ETL --> EDA --> Modelado --> API de inferencia**.
4. **Documentación profesional**
   Elaboración de un entregable técnico de **50+ páginas** y un README estructurado para uso profesional.
5. **Trabajo colaborativo efectivo**
   Coordinación exitosa de **5 integrantes**, con roles definidos y entregables integrados.

## 📚 Recursos Adicionales
* 📄 **Documentación técnica completa**: Disponible en la sección [Documentación Técnica](#7-documentación-técnica)
* 📊 **Presentación del proyecto**: [FlightOnTime_Presentation.pptx](#)
* 🎥 **Video demostrativo**: YouTube - *Demo FlightOnTime* (pendiente)

## 💬 Contacto y Soporte

Para consultas sobre el proyecto, por favor contacta a cualquier miembro del equipo a través de sus perfiles de LinkedIn listados en la [Sección 8](#8-equipo-de-desarrollo-data-science).


<div align="center">
  
### ⭐ Si este proyecto te resultó útil, considera darle una estrella en GitHub

**Desarrollado con** ❤️ **por el Equipo H12-25-L-Equipo 38**

</div>

