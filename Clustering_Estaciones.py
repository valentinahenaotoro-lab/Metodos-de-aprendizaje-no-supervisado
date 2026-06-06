import pandas as pd
from sklearn.cluster import KMeans

# 1. Cargar los datos de las estaciones
print("Cargando datos de movilidad urbana...")
datos = pd.read_csv("datos_estaciones.csv")

print("\nMuestra de las estaciones registradas:")
print(datos.head())

# 2. Configurar y entrenar el modelo K-Means (Queremos separar en 2 grupos)
print("\nEntrenando modelo de aprendizaje no supervisado (K-Means)...")
modelo_kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
modelo_kmeans.fit(datos)

# 3. Asignar las etiquetas automáticas a nuestros datos originales
datos['grupo_asignado'] = modelo_kmeans.labels_

print("\nVariables aprendidas por el algoritmo (Centros de cada grupo):")
# Grupo 0 y Grupo 1
print(modelo_kmeans.cluster_centers_)

# 4. Prueba interactiva para el usuario en tiempo real
print("\n=============================================")
print("  EVALUACIÓN DE NUEVA ESTACIÓN (NO SUPERVISADO) ")
print("=============================================\n")

v_pasajeros = int(input("Cantidad de pasajeros por hora: "))
v_espera = int(input("Tiempo de espera promedio (minutos): "))
v_rutas = int(input("Número de rutas que pasan por la estación: "))

# Formatear la nueva consulta
nueva_estacion = pd.DataFrame([[v_pasajeros, v_espera, v_rutas]], columns=['pasajeros_hora', 'tiempo_espera_min', 'rutas_disponibles'])

# Predecir a qué grupo pertenece
grupo_predicho = modelo_kmeans.predict(nueva_estacion)

print("\n---------------------------------------------")
if grupo_predicho[0] == 1:
    print("ANÁLISIS IA: Pertenece al GRUPO A - Alta congestión vial. 🔴")
    print("Acción recomendada: Enviar flota de refuerzo.")
else:
    print("ANÁLISIS IA: Pertenece al GRUPO B - Flujo de pasajeros bajo/estable. 🟢")
    print("Acción recomendada: Operación bajo itinerario normal.")
print("---------------------------------------------")