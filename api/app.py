from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI(title="API Predicción de Retrasos de Vuelos")

# -------------------------------------------------
# Rutas absolutas correctas
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELO_PATH = os.path.join(
    BASE_DIR,
    "..",
    "Modelos",
    "RandomForestClassifier",
    "RandomForestClassifier_Final",
    "modelo_vuelos_rf.joblib"
)

ENCODER_PATH = os.path.join(
    BASE_DIR,
    "..",
    "Modelos",
    "RandomForestClassifier",
    "RandomForestClassifier_Final",
    "encoder_vuelos_rf.joblib"
)

modelo = joblib.load(MODELO_PATH)
encoder = joblib.load(ENCODER_PATH)

# -------------------------------------------------
# Esquema de entrada
# -------------------------------------------------
class DatosVuelo(BaseModel):
    MONTH: int
    DAY_OF_WEEK: int
    ORIGIN: str
    DEST: str
    AIRLINE_CODE: str
    CRS_DEP_TIME: str
    CRS_ARR_TIME: str
    DISTANCE: float
    CRS_ELAPSED_TIME: float

@app.get("/")
def home():
    return RedirectResponse(url="/docs")

@app.post("/predict")
def predict(vuelo: DatosVuelo):
    try:
        # Extraer hora de strings "HH:MM"
        dep_hour = int(vuelo.CRS_DEP_TIME.split(":")[0])
        arr_hour = int(vuelo.CRS_ARR_TIME.split(":")[0])

        # Preparar diccionario con columnas exactas del modelo
        data = {
            "AIRLINE_CODE": vuelo.AIRLINE_CODE,
            "ORIGIN": vuelo.ORIGIN,
            "DEST": vuelo.DEST,
            "MONTH": vuelo.MONTH,
            "DAY_OF_WEEK": vuelo.DAY_OF_WEEK,
            "CRS_DEP_HOUR": dep_hour,
            "CRS_ARR_HOUR": arr_hour,
            "DISTANCE": vuelo.DISTANCE,
            "CRS_ELAPSED_TIME": vuelo.CRS_ELAPSED_TIME
        }

        df = pd.DataFrame([data])

        # Transformar variables categóricas con encoder
        cat_vars = ["AIRLINE_CODE", "ORIGIN", "DEST"]
        df[cat_vars] = encoder.transform(df[cat_vars].astype(str))

        # Reordenar columnas según entrenamiento
        columnas = [
            "AIRLINE_CODE",
            "ORIGIN",
            "DEST",
            "MONTH",
            "DAY_OF_WEEK",
            "CRS_DEP_HOUR",
            "CRS_ARR_HOUR",
            "DISTANCE",
            "CRS_ELAPSED_TIME"
        ]
        df = df[columnas]

        # Predicción
        prob = modelo.predict_proba(df)[:, 1][0]
        prediction = int(prob >= 0.4)  # 0 = A tiempo, 1 = Retrasado

        # Retornar salida cruda para el backend
        return {
            "prediction": prediction,
            "probability": round(prob, 4)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
