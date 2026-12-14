from config import MODELS_DIR
from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Recupero el modelo entrenado, el escalador y las conversiones de cada modelo usando pickle
with open(MODELS_DIR / 'penguins_logreg.pkl', 'rb') as f:
    dv, scaler, model, especies = pickle.load(f)

# Creo los endpoints para cada modelo
@app.route('/predict_logreg', methods=['POST'])
def predict_logreg():
    pinguino = request.get_json() # recojo el json del cliente y lo guardo en un diccionario
    pinguino = pd.DataFrame([pinguino]) # Lo convierto a DataFrame
    pinguino[['culmen_length_mm', 'flipper_length_mm', 'body_mass_g']] = scaler.transform(pinguino[['culmen_length_mm', 'flipper_length_mm', 'body_mass_g']]) # Lo transformo con el scaler para que esté en almsima escala con que se entrenóp
    pinguino_dv = dv.transform(pinguino.to_dict(orient='records')) # Lo transformo usando DictVectorizer para usarlo como entrada para el modelo entrenado
    prediction = model.predict(pinguino_dv)
    num_a_especie = {v: k for k, v in especies.items()} # Deshago la traducción de texto a número
    species = num_a_especie[prediction[0]]

    return jsonify({'species': species}) # Devuelvo al cliente el json con el nombre de especie predicha

if __name__ == "__main__":
    app.run(debug=True, port=8001)