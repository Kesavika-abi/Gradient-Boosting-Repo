
# ✈ Flight Ticket Price Prediction (Gradient Boosting)

A **Flask-based Machine Learning web application** that predicts the price of a flight ticket based on user input such as **Airline, Source, Destination, Date, Stops, and Distance**.  
The prediction is powered by a **Gradient Boosting Regressor** trained on a flight price dataset.

---

## 🔍 Overview
This project allows users to enter flight details through a **modern web form** and instantly get the predicted ticket price.  
It uses **feature engineering** and **Gradient Boosting** to provide accurate price estimates.

---

## ✨ Features
- 📌 Predicts flight ticket price based on multiple factors
- 🤖 Uses **Gradient Boosting Regressor** for accurate predictions
- 📂 CSV dataset for easy updates
- 🖥 Modern **HTML/CSS frontend** with dropdown selection
- ⚡ Flask-powered real-time prediction

---

## 🛠 Tech Stack
- **Python 3.10+**
- **Flask**
- **scikit-learn**
- **pandas**
- **numpy**
- **HTML5 / CSS3**

---

## 📂 Project Structure
![structure](image.png)


---

## ⚙ Installation & Setup

### 1️⃣ Clone the Repository

git clone https://github.com/kesavika-abi/flight-price-prediction.git
cd flight-price-prediction

### 2️⃣ Install Dependencies

pip install -r requirements.txt

### 3️⃣ Train the Model

python train_model.py
This will create:

model/model.pkl

model/label_encoders.pkl

### 4️⃣ Run the Web App

python app.py
Open in your browser:

http://127.0.0.1:5000/

### 📸 Screenshots
🖥 Input Form

![input](input.png)

📊 Prediction Result

![result](result.png)

### 💡 Use Cases
🛫 Airline ticket pricing prediction

📊 Travel analytics platforms

🎓 Machine Learning regression demonstration

### 📌 Future Enhancements
📆 Use a date picker instead of separate day/month fields

🌍 Support for more cities and airlines

☁ Deploy online via Heroku, Render, or AWS
