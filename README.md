# 🏠 House Price Prediction ML System

## 📌 Overview

This project is an end-to-end Machine Learning system that predicts house prices based on property features such as area, number of bedrooms, bathrooms, floors, and age.

The system includes:

* Data generation & preprocessing
* Regression model training
* Model evaluation
* FastAPI backend for real-time predictions
* Frontend UI for user interaction

---

## 🎯 Objective

To build a real-world ML pipeline that estimates house prices and exposes predictions via an API and frontend interface.

---

## 🏢 Industry Relevance

This project simulates how:

* Real estate platforms estimate property prices
* Banks evaluate property value for loans
* Investors analyze property worth
* PropTech companies build valuation systems

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* FastAPI
* HTML, JavaScript

---

## 📊 Features Used

* Area (sqft)
* Bedrooms
* Bathrooms
* Floors
* Age of property

---

## 🤖 Models Used

* Linear Regression
* Random Forest Regressor

---

## 📈 Model Evaluation Metrics

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² Score

---

## 📊 Results (Example Output)

```
Linear Regression
MAE: 450000
RMSE: 520000
R2: 0.91

Random Forest
MAE: 300000
RMSE: 400000
R2: 0.95
```

---

## 🧪 Sample Prediction

```
Input:
Area = 2000
Bedrooms = 3
Bathrooms = 2
Floors = 2
Age = 10

Output:
Predicted Price: ₹ 85,00,000
```

---

## 📸 Screenshots

### 📊 Pairplot

![Pairplot](images/pairplot.png)

### 🔥 Correlation Heatmap

![Heatmap](images/heatmap.png)

### 📉 Actual vs Predicted

![Prediction Graph](images/actual_vs_predicted.png)


### 💻 Frontend UI

![Frontend](images/frontend.png)
![Prediction](images/prediction.png)
---

## 🚀 How to Run the Project

### 1️⃣ Clone Repository

```bash
git clone https://github.com/perumalachaitanya/house-price-prediction-ml-system.git
cd house-price-prediction-ml-system
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

Activate:

**Windows**

```bash
venv\Scripts\activate
```
### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run ML Script

```bash
python main.py
```

### 5️⃣ Run FastAPI Server

```bash
uvicorn serving.app:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

### 6️⃣ Run Frontend

Open `index.html` in your browser

---

## 📁 Project Structure

```
House-Price-Prediction/
│
├── data/
├── images/
├── models/
├── serving/
├── main.py
├── index.html
├── requirements.txt
└── README.md
```

---

## 💡 Key Learnings

* Data preprocessing and feature engineering
* Regression modeling techniques
* Model evaluation and comparison
* Building REST APIs using FastAPI
* Connecting ML model with frontend UI
* Deploying ML systems

---

## 🚀 Future Improvements

* Use real dataset (Kaggle Ames Housing)
* Add XGBoost for better accuracy
* Deploy frontend using React/Next.js
* Add explainability (SHAP)

---

## 👨‍💻 Author

P.S.Chaitanya Sree

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!
