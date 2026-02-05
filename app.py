import streamlit as st
import pickle

st.set_page_config(page_title="Fake News Detection")
st.title("📰 Fake News Detection System")

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

news = st.text_area("Enter news text")

if st.button("Check News"):
    if news.strip() == "":
        st.warning("Please enter text")
    else:
        vector = vectorizer.transform([news])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("✅ REAL NEWS")
        else:
            st.error("❌ FAKE NEWS")
