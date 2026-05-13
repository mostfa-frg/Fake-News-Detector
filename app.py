import streamlit as st
import tensorflow as tf
import pickle
import re

st.set_page_config(page_title="Smart News Verifier", page_icon="🔍")

# 2. Text Cleaning Function (Matches your project logic)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)      
    text = re.sub(r'\s+', ' ', text).strip() 
    return text

# 3. Load Model and Vectorizer
@st.cache_resource # Ensures model is only loaded once
def load_assets():
    model = tf.keras.models.load_model('news_model.h5')
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return model, tfidf

try:
    model, tfidf = load_assets()
except Exception as e:
    st.error("Error: Model files not found. Please ensure you have saved 'news_model.h5' and 'tfidf_vectorizer.pkl' from your notebook.")

# 4. User Interface
st.title("🔍 Smart News Verifier")
st.subheader("Fake News Detector")
st.markdown("""
Paste the news content below to check its authenticity using AI-powered analysis.
""")

# User Input
user_input = st.text_area("Enter news text here:", height=200, placeholder="Type or paste news content here...")

if st.button("Analyze News"):
    if user_input.strip() == "":
        st.warning("Please enter some text first!")
    else:
        # Pre-processing
        cleaned_text = clean_text(user_input)
        vectorized_text = tfidf.transform([cleaned_text]).toarray()
        
        # Prediction
        with st.spinner('Analyzing content...'):
            prediction_prob = model.predict(vectorized_text, verbose=0)[0][0]
        
        # Display Results
        st.markdown("---")
        if prediction_prob > 0.5:
            confidence = prediction_prob * 100
            st.success(f"### Result: REAL ✅")
            st.info(f"Confidence Level: {confidence:.2f}%")
        else:
            confidence = (1 - prediction_prob) * 100
            st.error(f"### Result: FAKE ❌")
            st.info(f"Confidence Level: {confidence:.2f}%")

# Footer
st.markdown("---")
st.caption("This model was built using Neural Networks and TF-IDF Vectorization.")