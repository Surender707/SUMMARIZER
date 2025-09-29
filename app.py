# 1. Import necessary libraries
from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from transformers import pipeline
import logging

logging.getLogger('tensorflow').setLevel(logging.ERROR)


app = Flask(__name__)
CORS(app) 

ENCODER_MODEL_PATH = 'encoder_model.keras'
DECODER_MODEL_PATH = 'decoder_model.keras'
ARTICLE_TOKENIZER_PATH = 'article_tokenizer.json'
SUMMARY_TOKENIZER_PATH = 'summary_tokenizer.json'
MAX_LENGTHS_PATH = 'max_lengths.json'

print("--- Loading all models and tokenizers into memory... ---")
try:
    encoder_model = load_model(ENCODER_MODEL_PATH)
    decoder_model = load_model(DECODER_MODEL_PATH)
    with open(ARTICLE_TOKENIZER_PATH, 'r', encoding='utf-8') as f:
        article_tokenizer = tokenizer_from_json(json.load(f))
    with open(SUMMARY_TOKENIZER_PATH, 'r', encoding='utf-8') as f:
        summary_tokenizer = tokenizer_from_json(json.load(f))
    with open(MAX_LENGTHS_PATH, 'r', encoding='utf-8') as f:
        max_lengths = json.load(f)
        max_input_len = max_lengths['max_input_len']
        max_target_len = max_lengths['max_target_len']
    reverse_target_word_index = {v: k for k, v in summary_tokenizer.word_index.items()}
    
    print("Loading Hugging Face t5-base model (this may take a moment on first run)...")
    hf_summarizer = pipeline("summarization", model="t5-base")
    
    print("--- Models and tokenizers loaded successfully! ---")

except Exception as e:
    print(f"FATAL ERROR loading models: {e}")
    print("Please ensure all .keras and .json files are in the same directory as app.py.")
    encoder_model = None

def summarize_with_custom_model(article_text):
    if encoder_model is None: return "Error: Custom model could not be loaded."
    text = article_text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    input_seq = article_tokenizer.texts_to_sequences([text])
    padded_seq = pad_sequences(input_seq, maxlen=max_input_len, padding='post')
    enc_out, enc_h, enc_c = encoder_model.predict(padded_seq, verbose=0)
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = summary_tokenizer.word_index['<start>']
    stop_condition = False
    decoded_sentence = ''
    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + [enc_out, enc_h, enc_c], verbose=0)
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = reverse_target_word_index.get(sampled_token_index, '')
        if sampled_word == '<end>' or len(decoded_sentence.split()) >= max_target_len - 1:
            stop_condition = True
            continue
        decoded_sentence += ' ' + sampled_word
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        enc_h, enc_c = h, c
    return decoded_sentence.strip()

def summarize_with_huggingface(long_article):
    try:
        word_count = len(long_article.split())
        
        if word_count < 35:
            raise ValueError("Input text is too short. Please provide at least 35 words for a meaningful summary.")
        
        min_len = int(word_count * 0.3)
        max_len = int(word_count * 0.5)

        summary = hf_summarizer(long_article, max_length=max_len, min_length=min_len, do_sample=False)
    

        return summary[0]['summary_text']
    except Exception as e:
        return str(e)

@app.route('/summarize', methods=['POST'])
def summarize_endpoint():
    data = request.get_json()
    if not data or 'text' not in data or 'model' not in data:
        return jsonify({'error': 'Invalid input.'}), 400
    
    article_text = data['text']
    model_type = data['model']
    
    if len(article_text.strip()) < 10:
        return jsonify({'error': 'Please enter more text to summarize.'}), 400

    if model_type == 'custom':
        summary = summarize_with_custom_model(article_text)
    elif model_type == 't5':
        summary = summarize_with_huggingface(article_text)
    else:
        return jsonify({'error': 'Invalid model type specified.'}), 400
    
    if "error" in summary.lower() or "too short" in summary.lower():
        return jsonify({'error': summary}), 400

    return jsonify({'summary': summary})

if __name__ == "__main__":
    app.run(host='127.0.0.1', port=5000, debug=False)