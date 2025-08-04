from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model & label encoders
model = pickle.load(open("model/model.pkl", "rb"))
encoders = pickle.load(open("model/label_encoders.pkl", "rb"))

@app.route('/')
def home():
    # Get dropdown options from encoders
    airlines = encoders['Airline'].classes_
    sources = encoders['Source'].classes_
    destinations = encoders['Destination'].classes_
    stops = encoders['Total_Stops'].classes_
    
    return render_template('index.html', airlines=airlines, sources=sources, destinations=destinations, stops=stops)

@app.route('/predict', methods=['POST'])
def predict():
    airline = request.form['Airline']
    source = request.form['Source']
    destination = request.form['Destination']
    total_stops = request.form['Total_Stops']
    distance_km = float(request.form['Distance_km'])
    journey_day = int(request.form['Journey_Day'])
    journey_month = int(request.form['Journey_Month'])

    # Encode categorical inputs
    airline_encoded = encoders['Airline'].transform([airline])[0]
    source_encoded = encoders['Source'].transform([source])[0]
    destination_encoded = encoders['Destination'].transform([destination])[0]
    stops_encoded = encoders['Total_Stops'].transform([total_stops])[0]

    # Prepare input for model
    features = np.array([[airline_encoded, source_encoded, destination_encoded, stops_encoded, distance_km, journey_day, journey_month]])
    
    # Predict
    prediction = model.predict(features)[0]

    return render_template('result.html', price=round(prediction, 2))

if __name__ == '__main__':
    app.run(debug=True)
