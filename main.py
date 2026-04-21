# Datos
import pandas as pd
import numpy as np

# Visualización
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

# Machine Learning
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Utilidades
import joblib
import warnings


warnings.filterwarnings("ignore")


from src.model import *

# 1. Cargar
df = cargar_datos("data/sample_data.csv")

# 2. Limpiar
df = limpiar_datos(df)

# 3. Outliers
df = tratar_outliers(df)

# 4. Preparar
X, X_scaled, scaler = preparar_datos(df)

# 5. Modelo
modelo = entrenar_kmeans(X_scaled)

# 6. Clusters
df = asignar_clusters(df, modelo, X_scaled)

# 7. ABC
df = clasificacion_abc(df)

# 8. Centroides
centroides = obtener_centroides(modelo, scaler)

# 9. Output
print(df.head())

# 10. Visualización
visualizar_clusters(df, centroides)

#11. Guardar Modelo
print("Guardando archivo...")
guardar_modelo(modelo)

import os
os.makedirs("output", exist_ok=True)
df.to_csv("output/resultados.csv", index=False)
print("Archivo guardado")