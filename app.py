import streamlit as st
import pickle

# Load the trained model and vectorizer
model = pickle.load(open("naive_bayes_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Streamlit app UI
st.set_page_config(page_title="Spam Message Classifier", page_icon="📧", layout="centered")

st.title("📧 Spam Message Detector")
st.write("Type a message below and find out whether it’s **Spam** or **Not Spam**.")

# User input
user_input = st.text_area("Enter your message here:")

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message before predicting.")
    else:
        # Preprocess and predict
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]
        
        # Display result
        if prediction == 1:
            st.error("🚨 This message is **Spam!**")
        else:
            st.success("✅ This message is **Not Spam.**")

# Optional: Add a footer
st.markdown("""
---
Made with ❤️ using Streamlit & Naive Bayes
""")
