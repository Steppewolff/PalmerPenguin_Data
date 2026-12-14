import json
import urllib.request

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

# Convierto el diccionario a JSON y lo envío al endpoint del modelo elegido
datos = json.dumps(pinguino).encode("utf-8")
peticion = urllib.request.Request(URL + "/predict_" + modelo, data=datos, headers={"Content-Type": "application/json"})

respuesta = urllib.request.urlopen(peticion)
resultado = json.loads(respuesta.read())

print("Especie predicha:", resultado["species"])
