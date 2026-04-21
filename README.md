# IA de Optimizacion de Inventarios

Sistema de clasificación de inventarios basado en Machine Learning (K-Means) y análisis ABC para optimizar decisiones de negocio.

## Problema

Las empresas pierden dinero por:
- mala gestión de inventario
- sobrestock o quiebres de stock
- decisiones basadas en intuición

---

## Solución

Este sistema:

- Segmenta productos con **K-Means**
- Clasifica inventario con método **ABC**
- Identifica patrones de compra y rentabilidad
- Automatiza análisis para toma de decisiones

---

## Resultado

### Visualización de Clusters

![Clusters](images/grafica_clusters.png)

---

### 🔹 Ejemplo de Output

| ITEM | CANTIDAD VENDIDA | COSTO | CLUSTER | CLASIFICACION |
|------|------------------|------|--------|---------------|
| 910040 | 10 | 46050 | 0 | B |
| 912190 | 10 | 421508 | 0 | B |

---

## Dataset

Ejemplo de estructura de datos:

```csv
ITEM;CANTIDAD VENDIDA;COSTO
910040;10;46050
912190;10;421508
```

---

## Como ejecutar

python main.py

