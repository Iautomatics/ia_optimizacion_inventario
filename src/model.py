import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.stats.mstats import winsorize

def cargar_datos(path):
    return pd.read_csv(path, encoding='latin-1', sep=';')

def limpiar_datos(df):
    df = df.drop(['LINEA', 'LINEA DE PARETO', 'FECHA', 'AÃO', 'MES', 'DIA'], axis=1)
    return df

from scipy.stats.mstats import winsorize

def tratar_outliers(df):
    df['CANTIDAD VENDIDA'] = winsorize(df['CANTIDAD VENDIDA'], limits=[0.01, 0.01])
    df['COSTO'] = winsorize(df['COSTO'], limits=[0.01, 0.01])
    return df

def preparar_datos(df):
    X = df[['CANTIDAD VENDIDA', 'COSTO']].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X, X_scaled, scaler

def entrenar_kmeans(X_scaled, n_clusters=3):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X_scaled)
    return kmeans

def asignar_clusters(df, modelo, X_scaled):
    df['CLUSTER'] = modelo.predict(X_scaled)
    return df

def clasificacion_abc(df):
    CLASIFICACION = {
        1: "C",
        2: "A",
        0: "B",
    }
    
    df['CLASIFICACION'] = df['CLUSTER'].map(CLASIFICACION)
    return df

def obtener_centroides(modelo, scaler):
    centroides_escalados = modelo.cluster_centers_
    centroides_reales = scaler.inverse_transform(centroides_escalados)
    return centroides_reales

def visualizar_clusters(df, centroides):
    plt.figure(figsize=(10, 6))
    
    sns.scatterplot(
        x='CANTIDAD VENDIDA',
        y='COSTO',
        hue='CLASIFICACION',
        data=df,
        palette='deep',
        s=80,
        alpha=0.7
    )
    
    plt.scatter(
        centroides[:, 0],
        centroides[:, 1],
        s=200,
        c='red',
        marker='X',
        label='Centroides'
    )
    
    plt.title('Clasificación de Inventario (ABC + KMeans)')
    plt.xlabel('Cantidad Vendida')
    plt.ylabel('Costo')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    plt.show()

def guardar_modelo(modelo, path="modelo.pkl"):
    import joblib
    joblib.dump(modelo, path)