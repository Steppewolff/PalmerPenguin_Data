# Clasificación de especies de pingüinos de Palmer

API con Flask que predice la especie de un pingüino (Adelie, Chinstrap o Gentoo) a partir de sus medidas, usando cuatro modelos: regresión logística, KNN, SVM y árbol de decisión.

## Estructura

- dataset/: datos originales.
- training/: un script de entrenamiento por modelo.
- models/: modelos entrenados (`.pkl`).
- config.py: rutas del proyecto.
- main.py: servidor Flask con los endpoints.
- client.py: cliente para probar la API.

## Instalación

conda env create -f environment.yml
conda activate palmer_penguins

## Uso

Todos los comandos se lanzan desde la raíz del proyecto.

1. Arrancar el servidor en el puerto 8001:

     python main.py
   
3. Lanzar el cliente:

     python client.py

## Endpoints

Todos reciben un POST con un JSON y devuelven diccionario con el valor de la especie estimada:

- /predict_logreg
- /predict_knn
- /predict_svm
- /predict_trees

Ejemplo de JSON de entrada:

{
  "island": "Biscoe",
  "culmen_length_mm": 46.1,
  "culmen_depth_mm": 13.2,
  "flipper_length_mm": 211,
  "body_mass_g": 4500,
  "sex": "FEMALE"
}

## Cliente

Se ha creado un cliente (client.py) que envía peticiones a los endpoints y muestra la especie predicha. Por terminal se van preguntando las características y al final arroja un resultado para la especie.
