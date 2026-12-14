import requests

URL = "http://localhost:8001"

print("Modelos disponibles: logreg, knn, svm, trees")
modelo = input("Modelo: ")

# pregunto por terminal y creo el diccionario con los datos que se introducen
pinguino = {}
pinguino["island"] = input("Isla (Biscoe, Dream, Torgersen): ")
pinguino["culmen_length_mm"] = float(input("Longitud del pico (mm): "))
pinguino["culmen_depth_mm"] = float(input("Profundidad del pico (mm): "))
pinguino["flipper_length_mm"] = float(input("Longitud de la aleta (mm): "))
pinguino["body_mass_g"] = float(input("Peso (g): "))
pinguino["sex"] = input("Sexo (MALE, FEMALE): ")

# Envío el diccionario como JSON al endpoint del modelo elegido
respuesta = requests.post(URL + "/predict_" + modelo, json=pinguino)
resultado = respuesta.json()

print("Especie predicha:", resultado["species"])
