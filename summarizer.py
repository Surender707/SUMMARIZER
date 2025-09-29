import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
import json
import re

print("Loading models and tokenizers...")
encoder_model = tf.keras.models.load_model(r'D:\Desktop\PROJECT\encoder_model.keras')
decoder_model = tf.keras.models.load_model(r'D:\Desktop\PROJECT\decoder_model.keras')

with open('article_tokenizer.json', 'r', encoding='utf-8') as f:
    article_tokenizer = tokenizer_from_json(json.load(f))

with open('summary_tokenizer.json', 'r', encoding='utf-8') as f:
    summary_tokenizer = tokenizer_from_json(json.load(f))

with open('max_lengths.json', 'r', encoding='utf-8') as f:
    max_lengths = json.load(f)
    max_input_len = max_lengths['max_input_len']
    max_target_len = max_lengths['max_target_len']

reverse_target_word_index = {v: k for k, v in summary_tokenizer.word_index.items()}

def generate_summary(text):
    text = text.lower()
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
        
        if (sampled_word == '<end>' or len(decoded_sentence.split()) >= max_target_len - 1):
            stop_condition = True
            continue
            
        decoded_sentence += ' ' + sampled_word
        
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        enc_h, enc_c = h, c
        
    return decoded_sentence.strip()

article_to_summarize = "the stock market saw a significant drop due to global uncertainty"
summary = generate_summary(article_to_summarize)

print("\nOriginal Article:", article_to_summarize)
print("Generated Summary:", summary)