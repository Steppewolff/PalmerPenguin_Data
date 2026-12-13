from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

with open('models/logreg.pck', 'rb') as f:
    dv, scaler, model, especies = pickle.load(f)

@app.route('/predict_logreg', methods=['POST'])
def predict_logreg():
    pinguino = request.get_json()
    return jsonify({'species': ...})

app.run(debug=True, port=8000)

if __name__ == "__main__":
    app.run(debug=True)