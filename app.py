from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        values = [float(x) for x in request.form.values()]

        # 🔥 Add Year automatically (IMPORTANT FIX)
        values.append(2026)

        # Convert to array
        final_input = np.array(values).reshape(1, -1)

        # Scale
        scaled = scaler.transform(final_input)

        # Predict
        prediction = model.predict(scaled)[0]
        prediction = 1 / (1 + np.exp(-prediction))

        return render_template(
            'index.html',
            prediction_text=f"Predicted Pollution Level: {prediction:.2f}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)