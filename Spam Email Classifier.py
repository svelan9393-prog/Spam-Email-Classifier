import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "text": [
        "Congratulations! You won a free lottery ticket",
        "Call me when you reach home",
        "Get cheap loans now",
        "Let's meet tomorrow for project discussion",
        "Win cash prizes instantly",
        "Your bank account has been credited",
        "Claim your free gift card",
        "Are we meeting today?"
    ],
    "label": [
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham"
    ]
}

df = pd.DataFrame(data)

# -----------------------------
# Train Model
# -----------------------------
X = df["text"]
y = df["label"]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("nb", MultinomialNB())
])

model.fit(X, y)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Spam Email Classifier", layout="centered")

st.title("📧 Spam Email Classifier")
st.write("Enter an email message to check whether it is Spam or Not Spam.")

user_input = st.text_area("Enter Email Text")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        prediction = model.predict([user_input])[0]
        probability = model.predict_proba([user_input]).max()

        st.subheader("Prediction Result")

        if prediction == "spam":
            st.error(f"🚨 This message is SPAM ({probability*100:.2f}% confidence)")
        else:
            st.success(f"✅ This message is NOT SPAM ({probability*100:.2f}% confidence)")

st.markdown("---")
st.caption("Mini Project using Streamlit & Machine Learning")
