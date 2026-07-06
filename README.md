# 📧 AI Driven Phishing Email Detection using NLP

## 📌 Project Overview

This project is an AI-powered Phishing Email Detection system that classifies messages as **Safe** or **Phishing (Spam)** using Natural Language Processing (NLP) and Machine Learning.

The application is built using **Python**, **Scikit-learn**, **TF-IDF Vectorization**, **Logistic Regression**, and **Streamlit**.

---

## 🚀 Features

- Detects Safe and Phishing (Spam) messages
- Uses Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression Model
- Interactive Streamlit Web Application
- User-friendly Interface

---

## 🛠 Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- TF-IDF Vectorizer
- Logistic Regression

---

## 📂 Project Structure

```
Phishing Email Detection/
│
├── dataset/
│   └── spam.csv
│
├── model/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

Dataset Used:

- SMS Spam Collection Dataset

Labels:

- Ham (0) → Safe Message
- Spam (1) → Phishing/Spam Message

---

## 🤖 Machine Learning Model

- Feature Extraction: TF-IDF Vectorizer
- Algorithm: Logistic Regression
- Train/Test Split: 80% / 20%

---

## 📈 Model Performance

**Accuracy:** **94.89%**

---

## ▶️ How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python train_model.py
```

### Run the application

```bash
python -m streamlit run app.py
```

---

## 📸 Application

The user enters an email or message.

The application predicts whether it is:

- ✅ Safe Message
- 🚨 Phishing / Spam Message

and displays the confidence score.

---

## 👨‍💻 Author

**Dhanush U Shetty**

Internship Project – AI Driven Phishing Email Detection using NLP