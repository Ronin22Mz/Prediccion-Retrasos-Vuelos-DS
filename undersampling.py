import pandas as pd
import numpy as np

# =========================
# CONFIGURACIÓN GENERAL
# =========================
DATA_PATH = "DataSet/vuelos_etl_limpio.csv"
OUTPUT_PATH = "DataSet/vuelos_modelo_limpio.csv"

# =========================
# 1. CARGA DEL DATASET
# =========================
df = pd.read_csv(DATA_PATH)

print("Dataset cargado")
print("Dimensiones iniciales:", df.shape)

# =========================
# 2. FILTRAR AÑOS 2019–2023
# =========================
df = df[df["YEAR"].between(2019, 2023)]
print("Tras filtrar años:", df.shape)

# =========================
# 3. ELIMINAR VUELOS CANCELADOS
# =========================
df = df[df["CANCELLED"] == 0]
print("Tras eliminar cancelados:", df.shape)

# =========================
# 4. DEFINIR VARIABLE OBJETIVO (ESTÁNDAR AVIACIÓN)
# =========================
# FLIGHT_STATUS:
# 0 → Vuelo puntual (ARR_DELAY <= 15)
# 1 → Vuelo retrasado (ARR_DELAY > 15)

df["FLIGHT_STATUS"] = (df["ARR_DELAY"] > 15).astype(int)

print("\nDistribución REAL de la variable objetivo:")
print(df["FLIGHT_STATUS"].value_counts())
print(df["FLIGHT_STATUS"].value_counts(normalize=True))

# =========================
# 5. VALIDACIÓN BÁSICA
# =========================
assert "FLIGHT_STATUS" in df.columns, "Variable objetivo no creada"
assert df["FLIGHT_STATUS"].isna().sum() == 0, "Valores nulos en la variable objetivo"

# =========================
# 6. GUARDAR DATASET FINAL
# =========================
df.to_csv(OUTPUT_PATH, index=False)

print("\nDataset limpio para modelado guardado en:")
print(OUTPUT_PATH)
