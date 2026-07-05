# 🏨 ML in Hospitality: Interpretable Forecasting of Booking Cancellations

## 📌 Overview
A machine learning web application that predicts hotel booking 
cancellations using historical reservation data, with SHAP-based 
interpretability for actionable insights.

## 🛠️ Tech Stack
- **Backend:** Django (Python)
- **ML:** Scikit-learn, SHAP, Pandas, NumPy
- **Frontend:** HTML, CSS, Bootstrap
- **Database:** SQLite

## 🎯 Features
- Predicts booking cancellation probability in real-time
- SHAP-based explanations for each prediction
- Interactive web dashboard for hotel managers
- User authentication and role-based access

## 📊 Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | ~88% |
| Precision | ~87% |
| Recall | ~84% |
| ROC-AUC | ~0.92 |

## 🚀 How to Run
```bash
git clone https://github.com/mohammedanastry1-web/ML-Hospitality-Booking-Cancellation-Forecasting.git
cd ML-Hospitality-Booking-Cancellation-Forecasting
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

## 👨‍💻 Author
**Mohammed Anas Khadri** — Full Stack Developer | AI/ML Enthusiast
