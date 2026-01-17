import pandas as pd
from datetime import datetime
import logging

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def build_features(input_data: dict) -> pd.DataFrame:
    """
    Convierte el input validado en un DataFrame
    y genera features numéricas para el modelo.
    
    Parámetros:
    -----------
    input_data : dict
        Diccionario con datos del vuelo validados por Pydantic
    
    Retorna:
    --------
    pd.DataFrame
        DataFrame de 1 fila con todas las features procesadas
    """
    # Convertir input a (FECHAS)
    fecha_p: datetime = input_data["fecha_partida"]
    fecha_l: datetime = input_data["fecha_llegada"]
    
    # Calculo de tiempo del vuelo
    tiempo_vuelo_s = (fecha_l - fecha_p).total_seconds()
    mins_transc = tiempo_vuelo_s / 60  # Convertir a minutos   
   
    # Log informativo (no validación, eso ya lo hizo Pydantic)
    if mins_transc > 24 * 60:  # Más de 24 horas
        logger.info(f"Vuelo largo detectado: {mins_transc/60:.1f} horas")
   
    # Descomponemos en horas y minutos
    hr_p, min_p = fecha_p.hour, fecha_p.minute
    hr_l, min_l = fecha_l.hour, fecha_l.minute
    
    # Conversion a minutos desde medianoche
    tv_inicio = hr_p * 60 + min_p # Ejemplo: 14:30 = 870 minutos
    tv_fin = hr_l * 60 + min_l    # Ejemplo: 17:00 = 1020 minutos
        
    # Construcción del diccionario de features
    features = {
        # Variables categóricas (serán codificadas por el encoder)
        "aerolinea": input_data["aerolinea"], # Ej: "AZ"
        "origen": input_data["origen"],       # Ej: "GIG"
        "destino": input_data["destino"],     # Ej: "EZE"
        # Features temporales
        "mes": fecha_p.month,                 # Ej: 1-12
        "dia": fecha_p.day,                   # Ej: 1-31
        "hora_partida": float(tv_inicio),
        
        "distancia": input_data["distancia"], # En millas
        "hora_llegada": float(tv_fin),
        "fl_num": input_data["fl_num"],       # Número de vuelo
        "dot_cod": input_data["dot_cod"],     # Código DOT
        "min_transc": float(mins_transc),     # Tiempo de vuelo en minutos (CALC)
        "dia_semana": fecha_p.weekday()       # 0-6 = lunes - domingo    
    }
    features_df = pd.DataFrame([features])
    # Log para debugging
    logger.debug(f"Features generadas: {list(features.keys())}")
    return features_df