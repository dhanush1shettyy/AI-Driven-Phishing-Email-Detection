import streamlit as st
import pickle
import re

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Phishing Email Detection",
    page_icon="📧",
    layout="centered"
)

# ---------------- Load Model ----------------
with open("model/model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("model/vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

# ---------------- Text Cleaning ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------------- Sidebar ----------------
st.sidebar.title("📌 Project Information")

st.sidebar.write("""
**Project:** AI Driven Phishing Email Detection

**Algorithm:** Random Forest

**Feature Extraction:** TF-IDF

**Dataset:** SMS Spam Collection

**Best Accuracy:** 97.76%
""")

# ---------------- Main Title ----------------
st.title("📧 AI-Driven Phishing Email Detection Using NLP")

st.write("Detect whether an email/message is **Safe** or **Phishing (Spam)** using Machine Learning.")

# ---------------- User Input ----------------
email = st.text_area(
    "Paste the Email or Message",
    height=250
)

# ---------------- Prediction ----------------
if st.button("🔍 Predict"):

    if email.strip() == "":
        st.warning("Please enter an email or message.")

    else:

        cleaned_email = clean_text(email)

        email_vector = vectorizer.transform([cleaned_email])

        prediction = model.predict(email_vector)

        probability = model.predict_proba(email_vector)

        confidence = probability.max() * 100

        st.divider()

        st.subheader("Prediction")

        if prediction[0] == 1:
            st.error("🚨 Phishing / Spam Message")
        else:
            st.success("✅ Safe Message")

        st.info(f"Confidence : {confidence:.2f}%")
        st.progress(confidence / 100)