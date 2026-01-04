import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# CONFIGURACIÓN GENERAL
# =========================
DATA_PATH = "DataSet/vuelos_etl_limpio.csv"
OUTPUT_PATH = "Modelos/undersampling_data/undersampling_data.csv"

RANDOM_STATE = 42
MAX_POR_CLASE = 1_000_000  # límite por clase para no destruir la RAM

# =========================
# 1. CARGA DEL DATASET
# =========================
print("Dataset cargado")
df = pd.read_csv(DATA_PATH)

print("Dimensiones iniciales:", df.shape)
print(df.head())

# =========================
# 2. FILTRAR AÑOS 2019–2023
# =========================
df = df[df["YEAR"].between(2019, 2023)]

# =========================
# 3. ELIMINAR VUELOS CANCELADOS
# =========================
# CANCELLED = 1 → vuelo cancelado
# CANCELLED = 0 → vuelo realizado
df = df[df["CANCELLED"] == 0]

print("\nDimensiones tras eliminar vuelos cancelados:", df.shape)

# =========================
# 4. DEFINIR VARIABLE OBJETIVO
# =========================
# FLIGHT_STATUS:
# 0 → No retrasado (DEP_DELAY <= 15)
# 1 → Retrasado    (DEP_DELAY > 15)

df["FLIGHT_STATUS"] = np.where(df["DEP_DELAY"] > 15, 1, 0)

print("\nDistribución de la variable objetivo:")
print(df["FLIGHT_STATUS"].value_counts())

# =========================
# 5. UNDERSAMPLING CONTROLADO
# =========================
df_0 = df[df["FLIGHT_STATUS"] == 0]
df_1 = df[df["FLIGHT_STATUS"] == 1]

n_min = min(len(df_0), len(df_1), MAX_POR_CLASE)

df_0_under = df_0.sample(n=n_min, random_state=RANDOM_STATE)
df_1_under = df_1.sample(n=n_min, random_state=RANDOM_STATE)

df_balanced = pd.concat([df_0_under, df_1_under])
df_balanced = df_balanced.sample(frac=1, random_state=RANDOM_STATE)  # shuffle

print("\nDistribución final por clase (balanceada):")
print(df_balanced["FLIGHT_STATUS"].value_counts())

print("\nDimensiones finales del dataset balanceado:", df_balanced.shape)

# =========================
# 6. VISUALIZACIÓN
# =========================
plt.figure(figsize=(6, 4))
df_balanced["FLIGHT_STATUS"].value_counts().plot(kind="bar")
plt.title("Distribución de clases tras Undersampling")
plt.xlabel("FLIGHT_STATUS (0=No retrasado, 1=Retrasado)")
plt.ylabel("Cantidad")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# =========================
# 7. GUARDAR DATASET
# =========================
df_balanced.to_csv(OUTPUT_PATH, index=False)

print("\nDataset balanceado guardado correctamente en:")
print(OUTPUT_PATH)
