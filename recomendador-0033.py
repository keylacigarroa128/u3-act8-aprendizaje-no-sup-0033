import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
# Keyla Paola Nc = 0033 | Fecha 2/dic/2026
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No. 12: Segmentación de objetos detectados en cámara de tráfico
datos_trafico_cv = {
    "BBox_ID": [f"OBJ-{i:03d}" for i in range(1, 13)],
    "Ancho_Pixeles": [40, 45, 38, 42, 320, 350, 340, 360, 140, 155, 135, 150],
    "Alto_Pixeles": [110, 120, 105, 115, 210, 230, 220, 240, 110, 125, 105, 120],
    "Clase_Visual": [
        "Peatón", "Ciclista", "Peatón", "Peatón",
        "Autobús", "Tráiler", "Camión", "Autobús",
        "Sedán", "SUV", "Compacto", "Sedán"
    ]
}

df = pd.DataFrame(datos_trafico_cv)

# Guardamos los datos originales en un archivo CSV
df.to_csv("datos/objetos_trafico.csv", index=False)

print("--- DATOS ORIGINALES DE OBJETOS DETECTADOS 0033 ---")
print(df.head(6))

# Seleccionamos las variables numéricas para entrenar el modelo
X = df[["Ancho_Pixeles", "Alto_Pixeles"]]

# Estandarizamos los datos
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de objetos
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada objeto a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- OBJETOS AGRUPADOS POR EL MODELO NC = 0033---")
print(df[["BBox_ID", "Clase_Visual", "Ancho_Pixeles",
          "Alto_Pixeles", "Segmento"]])

# Diccionario de recomendaciones por segmento
catalogo_recomendaciones = {
    0: "Detectar y monitorear peatones y ciclistas",
    1: "Identificar vehículos de carga pesada y autobuses",
    2: "Clasificar y monitorear automóviles particulares"
}

# Asignamos una recomendación según el segmento detectado
df["Accion_Recomendada"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE CLASIFICACIÓN DE TRÁFICO ACTIVO ---")

for _, fila in df.iterrows():
    print(
        f"Objeto {fila['BBox_ID']} "
        f"(Grupo {fila['Segmento']}) -> "
        f"Clase: {fila['Clase_Visual']} -> "
        f"Acción: {fila['Accion_Recomendada']}"
    )

# Guardamos los resultados finales
df.to_csv("datos/objetos_trafico_segmentados.csv", index=False)

# GRAFICA 1: VISUALIZACION DE LOS CLUSTERS

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Ancho_Pixeles",
    y="Alto_Pixeles",
    hue="Segmento",
    palette="viridis",
    s=120
)

plt.title("Segmentación de objetos detectados en tráfico 0033")
plt.xlabel("Ancho en píxeles")
plt.ylabel("Alto en píxeles")
plt.legend(title="Segmentos")
plt.grid(True)
plt.show()
print("\n--- RESULTADOS GUARDADOS CORRECTAMENTE ---")
print("Keyla Paola Nc = 0033 | Fecha 2/dic/2026")