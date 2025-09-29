import os
import re
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, MultiHeadAttention
from transformers import pipeline

# --- Global Configuration & File Paths ---
ENCODER_MODEL_PATH = 'encoder_model.keras'
DECODER_MODEL_PATH = 'decoder_model.keras'
ARTICLE_TOKENIZER_PATH = 'article_tokenizer.json'
SUMMARY_TOKENIZER_PATH = 'summary_tokenizer.json'
MAX_LENGTHS_PATH = 'max_lengths.json'

# NOTE: The training function is now in train.py and should be run separately.

# --- Part 2: Custom Model Summarizer (from summarizer.py) ---

def summarize_with_custom_model(article_text):
    """
    Generates a summary for the given text using the trained custom model.
    """
    print("\n--- Summarizing with Custom Trained Model ---")
    print("Loading models and tokenizers...")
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
    except IOError:
        print("\nERROR: Model files not found. Please run the training first with 'train.py'.")
        return "ERROR: Model not found. Please train the model first."

    reverse_target_word_index = {v: k for k, v in summary_tokenizer.word_index.items()}
    
    # Preprocess the input text
    # UPDATED: Regex matches the new training script
    text = article_text.lower()
    text = re.sub(r'[^a-z\s<>?!.,\']', '', text)
    input_seq = article_tokenizer.texts_to_sequences([text])
    padded_seq = pad_sequences(input_seq, maxlen=max_input_len, padding='post', truncating='post')

    # Generate summary
    enc_out, enc_h, enc_c = encoder_model.predict(padded_seq, verbose=0)
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = summary_tokenizer.word_index['<start>']

    stop_condition = False
    decoded_sentence = ''
    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + [enc_out, enc_h, enc_c], verbose=0)
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = reverse_target_word_index.get(sampled_token_index, '')

        if sampled_word == '<end>' or sampled_word == '<unk>' or len(decoded_sentence.split()) >= max_target_len - 1:
            stop_condition = True
            continue
        
        decoded_sentence += ' ' + sampled_word
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        enc_h, enc_c = h, c

    print("\nOriginal Article:", article_text)
    print("Generated Summary:", decoded_sentence.strip())
    return decoded_sentence.strip()


# --- Part 3: Pre-trained Model Summarizer (from easy.py) ---

def summarize_with_huggingface(long_article):
    """
    Generates a summary for the given text using a pre-trained Hugging Face model.
    """
    print("\n--- Summarizing with Pre-trained T5-Small Model ---")
    try:
        summarizer = pipeline("summarization", model="t5-small")
        
        word_count = len(long_article.split())
        min_len = int(word_count * 0.3)
        max_len = int(word_count * 0.5)
        
        if min_len < 10:
            min_len = 10
        if max_len < 20:
            max_len = 20
            
        summary = summarizer(long_article, max_length=max_len, min_length=min_len, do_sample=False)

        print("\nOriginal Article:", long_article.strip().replace('\n', ' '))
        print("Generated Summary:", summary[0]['summary_text'])
        return summary[0]['summary_text']
    except Exception as e:
        print(f"An error occurred with the Hugging Face pipeline: {e}")
        return "An error occurred with the T5 model."

# --- Main Execution Logic ---

if __name__ == "__main__":
    while True:
        print("\n==============================")
        print(" Text Summarization Project")
        print("==============================")
        print("1. Train custom model (run train.py script)")
        print("2. Summarize with custom model")
        print("3. Summarize with pre-trained T5 model (Hugging Face)")
        print("4. Exit")
        choice = input("Enter your choice (1-4): ")

        if choice == '1':
            print("Please run the 'train.py' script directly to train the model.")
        elif choice == '2':
            article_to_summarize = input("Enter the article text to summarize: ")
            if not article_to_summarize.strip():
                article_to_summarize = "Artificial intelligence is rapidly evolving, moving beyond simple task automation to complex creative endeavors."
            summarize_with_custom_model(article_to_summarize)
        elif choice == '3':
            long_article = input("Enter the article text to summarize (press Enter for a default example): ")
            if not long_article.strip():
                long_article = """The James Webb Space Telescope (JWST) has captured stunning new images of the 
                Pillars of Creation, a stellar nursery located 6,500 light-years away in the Eagle Nebula."""
            summarize_with_huggingface(long_article)
        elif choice == '4':
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 4.")
