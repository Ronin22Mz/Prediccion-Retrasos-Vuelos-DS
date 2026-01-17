import pandas as pd
import numpy as np

def predict_delay(
    model,
    encoder,
    features_df: pd.DataFrame
) -> tuple[str, float]:
    """
    Ejecuta la inferencia completa:
    - Encoding
    - Predicción
    - Probabilidad
    """

    # Map DF -> encoder
    CAT_MAP = {
        "aerolinea": "AIRLINE_CODE",# 'aerolinea' en DataFrame → 'AIRLINE' en encoder
        "origen": "ORIGIN",    # 'origen' en DataFrame → 'ORIGIN' en encoder
        "destino": "DEST"      # 'destino' en DataFrame → 'DEST' en encoder
    }
    
    CAT_COLS = list(CAT_MAP.keys())
    
    # Separacion de variables categoricas y numericas
    X_cat = features_df[CAT_COLS].copy()
    X_num = features_df.drop(columns=CAT_COLS)
    
    # Encoding categórico 
    encoded_cols = []

    for df_col, enc_col in CAT_MAP.items():
        if enc_col not in encoder:
            raise ValueError(f"Encoder '{enc_col}' no encontrado")
        valores = X_cat[df_col].astype(str).values
        encoded = encoder[enc_col].transform(valores)
        encoded_cols.append(encoded.reshape(-1, 1))

    # Concatenar categóricas codificadas
    X_cat_encoded = np.hstack(encoded_cols)
        
    # Concatenación
    X_final = np.hstack([
        X_cat_encoded,
        X_num.values
    ])
    np.set_printoptions(suppress=True)
    print(X_final)
    # predict_proba retorna [[prob_clase_0, prob_clase_1]]
    # Extraemos probabilidad de retraso (clase 1)
    probab = model.predict_proba(X_final)[0, 1] # Predicción de retraso
    prediction_label = "Retrasado" if probab >= 0.5 else "A Tiempo" # Regla de clasificacion
    return prediction_label, float(probab*100)

