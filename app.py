import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. App Title & Description
st.title("Email Spam Detection App")
st.write("Enter an email or message below to check if it is Spam or Not Spam (Ham).")

# 2. Load Data & Train Model (Cached so it runs fast)
@st.cache_resource
def train_model():
    # NOTE: Replace this sample data or load your CSV file from GitHub
    # Example: df = pd.read_csv("spam.csv")
    data = {
        "text": [
            "Congratulations! You won a free $1000 gift card. Click here now!",
            "Hey, are we still meeting for lunch today at 1 PM?",
            "URGENT: Your bank account has been suspended. Verify your details.",
            "Please find the attached project report for tomorrow's meeting.",
            "Win a brand new iPhone! Reply WIN to claim your prize.",
            "Can you send me the notes from today's class?"
        ],
        "label": [1, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Not Spam
    }
    df = pd.DataFrame(data)
    
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["text"])
    y = df["label"]
    
    model = MultinomialNB()
    model.fit(X, y)
    return vectorizer, model

vectorizer, model = train_model()

# 3. User Input Box
user_input = st.text_area("Paste the email text here:", height=150)

# 4. Predict Button
if st.button("Check Email"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        input_data = vectorizer.transform([user_input])
        prediction = model.predict(input_data)[0]
        
        if prediction == 1:
            st.error("🚨 This looks like **SPAM**!")
        else:
            st.success("✅ This looks like a **Normal Email (Not Spam)**.")
