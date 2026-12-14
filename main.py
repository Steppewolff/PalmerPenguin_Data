from config import MODELS_DIR
from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Recupero el modelo entrenado, el escalador y las conversiones de cada modelo usando pickle
with open(MODELS_DIR / 'penguins_logreg.pkl', 'rb') as f:
    dv_logreg, scaler_logreg, model_logreg, especies_logreg = pickle.load(f)
    
with open(MODELS_DIR / 'penguins_knn.pkl', 'rb') as f:
    dv_knn, scaler_knn, model_knn, especies_knn = pickle.load(f)

with open(MODELS_DIR / 'penguins_svm.pkl', 'rb') as f:
    dv_svm, scaler_svm, model_svm, especies_svm = pickle.load(f)

with open(MODELS_DIR / 'penguins_trees.pkl', 'rb') as f:
    dv_trees, scaler_trees, model_trees, especies_trees = pickle.load(f)

# Creo los endpoints para cada modelo
@app.route('/predict_logreg', methods=['POST'])
def predict_logreg():
    pinguino = request.get_json() # recojo el json del cliente y lo guardo en un diccionario
    pinguino = pd.DataFrame([pinguino]) # Lo convierto a DataFrame
    pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']] = scaler_logreg.transform(pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']]) # Lo transformo con el scaler para que esté en almsima escala con que se entrenóp
    pinguino_dv = dv_logreg.transform(pinguino.to_dict(orient='records')) # Lo transformo usando DictVectorizer para usarlo como entrada para el modelo entrenado
    prediction = model_logreg.predict(pinguino_dv)
    num_a_especie = {v: k for k, v in especies_logreg.items()} # Deshago la traducción de texto a número
    species = num_a_especie[prediction[0]]

    return jsonify({'species': species}) # Devuelvo al cliente el json con el nombre de especie predicha

@app.route('/predict_knn', methods=['POST']) # Igual que el de regresión logísitica, solo cambio el modelo que recupero
def predict_knn():
    pinguino = request.get_json() # recojo el json del cliente y lo guardo en un diccionario
    pinguino = pd.DataFrame([pinguino]) # Lo convierto a DataFrame
    pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']] = scaler_knn.transform(pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']]) # Lo transformo con el scaler para que esté en almsima escala con que se entrenóp
    pinguino_dv = dv_knn.transform(pinguino.to_dict(orient='records')) # Lo transformo usando DictVectorizer para usarlo como entrada para el modelo entrenado
    prediction = model_knn.predict(pinguino_dv)
    num_a_especie = {v: k for k, v in especies_knn.items()} # Deshago la traducción de texto a número
    species = num_a_especie[prediction[0]]

    return jsonify({'species': species}) # Devuelvo al cliente el json con el nombre de especie predicha

@app.route('/predict_svm', methods=['POST']) # Igual que los anteriores, solo cambio el modelo que recupero
def predict_svm():
    pinguino = request.get_json() # recojo el json del cliente y lo guardo en un diccionario
    pinguino = pd.DataFrame([pinguino]) # Lo convierto a DataFrame
    pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']] = scaler_svm.transform(pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']]) # Lo transformo con el scaler para que esté en almsima escala con que se entrenóp
    pinguino_dv = dv_svm.transform(pinguino.to_dict(orient='records')) # Lo transformo usando DictVectorizer para usarlo como entrada para el modelo entrenado
    prediction = model_svm.predict(pinguino_dv)
    num_a_especie = {v: k for k, v in especies_svm.items()} # Deshago la traducción de texto a número
    species = num_a_especie[prediction[0]]

    return jsonify({'species': species}) # Devuelvo al cliente el json con el nombre de especie predicha

@app.route('/predict_trees', methods=['POST']) # Igual que los anteriores, solo cambio el modelo que recupero
def predict_trees():
    pinguino = request.get_json() # recojo el json del cliente y lo guardo en un diccionario
    pinguino = pd.DataFrame([pinguino]) # Lo convierto a DataFrame
    pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']] = scaler_trees.transform(pinguino[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']]) # Lo transformo con el scaler para que esté en almsima escala con que se entrenóp
    pinguino_dv = dv_trees.transform(pinguino.to_dict(orient='records')) # Lo transformo usando DictVectorizer para usarlo como entrada para el modelo entrenado
    prediction = model_trees.predict(pinguino_dv)
    num_a_especie = {v: k for k, v in especies_trees.items()} # Deshago la traducción de texto a número
    species = num_a_especie[prediction[0]]

    return jsonify({'species': species}) # Devuelvo al cliente el json con el nombre de especie predicha


if __name__ == "__main__":
    app.run(debug=True, port=8001)