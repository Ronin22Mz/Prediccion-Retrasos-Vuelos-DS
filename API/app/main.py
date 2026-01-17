from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import os
from pathlib import Path
from datetime import datetime

# Importamos nuestros modulos
from app.schemas import FlightInput, PredictionOutput
from app.features import build_features
from app.inference import predict_delay
   
# Usamos Path para compatibilidad entre sistemas operativos
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "Modelos"
MODEL_PATH = MODELS_DIR / "modelFULLRF_FlightOnTime.joblib"
ENCODER_PATH = MODELS_DIR / "labelFULLRFencod_FlightOntime.joblib"
   
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gestor de ciclo de vida de la aplicación.
    
    Carga el modelo y encoder UNA SOLA VEZ al iniciar,
    evitando recargar en cada petición (mejora performance ~100x).
    """
    print("Iniciando carga de modelos...")
    
    # Validacion de existencia de archivos
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {MODEL_PATH}")
    if not ENCODER_PATH.exists():
        raise FileNotFoundError(f"Encoder no encontrado: {ENCODER_PATH}")
    
    # Manejo de errores en carga de modelo y encoder
    try:
        # Carga del modelo Random Forest entrenado
        app.state.model = joblib.load(MODEL_PATH)
        # Carga del encoder para transformar variables categóricas (aerolinea, origen, destino)
        app.state.encoder = joblib.load(ENCODER_PATH)
        # Verificación de carga de modelo y encoder
        print(f"Modelo cargado: {type(app.state.model).__name__}")
        print(f"Encoder cargado: {type(app.state.encoder).__name__}")
    except Exception as e:
        print(f"Error cargando modelos: {str(e)}")
        # Inicializamos como (None) para manejo posterior
        app.state.model = None
        app.state.encoder = None       
    yield
    print("Liberando recursos...")
    app.state.model = None
    app.state.encoder = None

# Inicialización de la aplicación FastAPI        
app = FastAPI(
    title="FlightOnTime prediccion API",
    version="1.0.0",
    description="""
    API para predecir retrasos de vuelos comerciales
    
    **Características:**
    - Predice retrasos con modelos de ML (Random Forest)
    - Validación automática de datos de entrada
    """,
    lifespan=lifespan # Usamos el gestor de contexto para la carga del modelo
)

@app.get("/estado")
async def verificar_estado():
    """
    Usado por sistemas de monitoreo y balanceadores de carga
    para verificar si la API está funcionando correctamente.
    
    RESPUESTA:
    - "estado": "correcto" si funcionamiento es correcto
    - "modelo_cargado": True/False si el modelo está cargado
    """
    # Verificación de estado del modelo y encoder
    estado_corr = app.state.model is not None and app.state.encoder is not None
    
    return {
        "estado": "correcto" if estado_corr else "error",
        "modelo_cargado": app.state.model is not None,
        "encoder_cargado": app.state.encoder is not None,
        "tiempo_act": datetime.now().isoformat()
    }

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: FlightInput) -> PredictionOutput:
    """
    Endpoint de predicción de retrasos de vuelos.
    
    Proceso:
    1. Valida datos de entrada (automático por Pydantic)
    2. Genera features de ingeniería
    3. Ejecuta predicción con modelo Random Forest
    4. Retorna resultado + probabilidad
        
    """
    # Verificación de carga de modelo y encoder
    if app.state.model is None or app.state.encoder is None:
        raise HTTPException(
            status_code=503,
            detail="Servicio no disponible. Modelos no cargados."
        )  
    try:      
        # Conversion a diccionario:
        # Ingresamos a los datos como un diccionario normal
        # Se valida que los datos de entrada cumplan con el esquema definido en FlightInput
        input_dict = input_data.model_dump()
    
        # Feature engineering: Transforma los datos crudos en features que el modelo puede usar
        features_df = build_features(input_dict)

        # Inferencia: Predicción RF + Ejecuta encoding categoricó + Calcula probabilidad
        prediccion, probab = predict_delay(
            model=app.state.model,    # Modelo cargado en memoria
            encoder=app.state.encoder,# Encoder cargado en memoria
            features_df=features_df   # DataFrame con features procesados
        )
        # Respuesta API: Pydantic valida el output según PredictionOutput
        return PredictionOutput(
            prevision=prediccion,        # Valor "Retrasado" o "A Tiempo" de predicción
            probabilidad=round(probab, 2)# Probabilidad reducida a 4 decimales
        )
    except ValueError as e:
        # Errores de validacion de usuario
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Errores internos del servidor 
        print(f"Error en predicción: {e}")
        raise HTTPException(
            status_code=500,
            detail="Error interno procesando la solicitud"
        ) 

if __name__ == "__main__":
    # EJECUCIÓN PARA DESARROLLO
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # Accesible desde cualquier IP
        port=8000,
        reload=True,      # Recarga automática en cambios
        log_level="info"
    )