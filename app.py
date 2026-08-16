import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = load_model('next_word_lstm.h5')

with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

max_sequence_len = 18  # same as training

def predict_next_words(seed_text, next_words=5):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
        predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)
        
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
        seed_text += " " + output_word
    return seed_text

# Streamlit UI
st.title("🔮 Next Word Predictor")
st.write("Enter some text and the model will predict the next words!")

input_text = st.text_input("Enter your text:", "Machine learning is")
num_words = st.slider("Number of words to predict:", 1, 10, 5)

if st.button("Predict"):
    result = predict_next_words(input_text, num_words)
    st.success(f"**Prediction:** {result}")
