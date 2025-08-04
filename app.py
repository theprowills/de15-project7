from flask import Flask
from flask import request
from flask import jsonify
import pandas as pd
from modules.Insurance_module import InsuranceModule

app = Flask(__name__)

@app.route("/")
def home():
    return "API Modeling from ML Prediction testtest"

@app.route("/predict", methods=['POST'])
def predict():
    data = request.get_json()
    df = pd.DataFrame(data)
    result_predict = InsuranceModule().runModel(df, typed='single')
    return jsonify(
        {
            "status" : "predicted",
            "predicted_result" : result_predict,
        }
    )

if __name__ == "__main__":
    app.run()