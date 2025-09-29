import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate, MultiHeadAttention, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import re
import json
from datasets import load_dataset
import os

# --- SIMPLIFICATION ---
# Use fewer CPU threads to be friendlier to laptops
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)

# --- SIMPLIFICATION --- Removed mixed-precision training for broader compatibility.

print("--- Loading 'cnn_dailymail' dataset from Hugging Face ---")
try:
    # --- SIMPLIFICATION --- Using a much smaller subset of the data (10k samples)
    dataset = load_dataset("cnn_dailymail", "3.0.0", split='train[:10000]')
    articles = [item['article'] for item in dataset]
    summaries = ['<start> ' + item['highlights'] + ' <end>' for item in dataset]
except Exception as e:
    print(f"Failed to load dataset. Error: {e}")
    exit()

print(f"--- Loaded {len(articles)} article/summary pairs ---")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s<>?!.,\']', '', text)
    return text

cleaned_articles = [clean_text(text) for text in articles]
cleaned_summaries = [clean_text(text) for text in summaries]

# --- SIMPLIFICATION --- Reduced vocabulary sizes
VOCAB_SIZE_ARTICLE = 10000
VOCAB_SIZE_SUMMARY = 8000

article_tokenizer = Tokenizer(num_words=VOCAB_SIZE_ARTICLE, filters='', oov_token='<unk>')
article_tokenizer.fit_on_texts(cleaned_articles)
input_sequences = article_tokenizer.texts_to_sequences(cleaned_articles)

summary_tokenizer = Tokenizer(num_words=VOCAB_SIZE_SUMMARY, filters='', oov_token='<unk>')
summary_tokenizer.fit_on_texts(cleaned_summaries)
target_sequences = summary_tokenizer.texts_to_sequences(cleaned_summaries)

# The +1 is for the padding token (0)
input_vocab_size = VOCAB_SIZE_ARTICLE + 1
target_vocab_size = VOCAB_SIZE_SUMMARY + 1

# Using slightly shorter sequences to save memory
max_input_len = 128
max_target_len = 40

encoder_input_data = pad_sequences(input_sequences, maxlen=max_input_len, padding='post', truncating='post')
decoder_input_data = pad_sequences(target_sequences, maxlen=max_target_len, padding='post', truncating='post')

# Teacher forcing: The target for each timestep is the next token in the sequence
decoder_target_data = np.zeros_like(decoder_input_data)
decoder_target_data[:, :-1] = decoder_input_data[:, 1:]

# --- MODEL ARCHITECTURE ---

# --- SIMPLIFICATION --- Reduced embedding and LSTM dimensions
embedding_dim = 128
latent_dim = 256

# ENCODER
encoder_inputs = Input(shape=(max_input_len,), name='encoder_input')
enc_emb = Embedding(input_vocab_size, embedding_dim, mask_zero=True)(encoder_inputs)

# --- SIMPLIFICATION --- Using a standard LSTM instead of Bidirectional
encoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name='encoder_lstm')
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
encoder_states = [state_h, state_c] # The context vector

# DECODER
decoder_inputs = Input(shape=(None,), name='decoder_input')
dec_emb_layer = Embedding(target_vocab_size, embedding_dim, mask_zero=True)
dec_emb = dec_emb_layer(decoder_inputs)

# --- SIMPLIFICATION --- Decoder LSTM now has `latent_dim` units, not `latent_dim * 2`
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm')
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

# ATTENTION
# --- SIMPLIFICATION --- Reduced num_heads and key_dim to match the new latent_dim
attention_layer = MultiHeadAttention(num_heads=4, key_dim=latent_dim, name='attention')
attention_result = attention_layer(query=decoder_outputs, value=encoder_outputs)

decoder_attention_concat_layer = Concatenate(axis=-1, name='decoder_attention_concat')
decoder_concat_input = decoder_attention_concat_layer([decoder_outputs, attention_result])
decoder_dropout = Dropout(0.4)(decoder_concat_input)

# OUTPUT
decoder_dense = Dense(target_vocab_size, activation='softmax', name='output_dense')
decoder_outputs = decoder_dense(decoder_dropout)

# COMPILE FULL MODEL
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Callbacks remain the same, they are good practice
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6, verbose=1)
early_stopping = EarlyStopping(monitor='val_loss', patience=3, verbose=1, restore_best_weights=True)

# TRAIN THE MODEL
model.fit([encoder_input_data, decoder_input_data[:, :-1]], decoder_target_data[:, 1:],
        # --- SIMPLIFICATION --- Reduced batch size
        batch_size=32,
        epochs=30,
        validation_split=0.15, # Using a slightly larger validation split
        callbacks=[early_stopping, reduce_lr])

# --- INFERENCE SETUP (for decoding summaries later) ---

# ENCODER MODEL
encoder_model = Model(encoder_inputs, [encoder_outputs] + encoder_states)

# DECODER MODEL
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
decoder_hidden_state_input = Input(shape=(max_input_len, latent_dim))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

dec_emb2 = dec_emb_layer(decoder_inputs)
decoder_outputs2, state_h2, state_c2 = decoder_lstm(dec_emb2, initial_state=decoder_states_inputs)
decoder_states2 = [state_h2, state_c2]

attention_result2 = attention_layer(query=decoder_outputs2, value=decoder_hidden_state_input)
decoder_concat_input2 = decoder_attention_concat_layer([decoder_outputs2, attention_result2])
decoder_dropout2 = Dropout(0.4)(decoder_concat_input2, training=False)
decoder_outputs2 = decoder_dense(decoder_dropout2)

decoder_model = Model(
    [decoder_inputs] + [decoder_hidden_state_input, decoder_state_input_h, decoder_state_input_c],
    [decoder_outputs2] + decoder_states2)

# --- SAVING MODEL COMPONENTS ---
print("\n--- Saving simplified model components ---")

# Create a directory to save the simplified model files
output_dir = "simplified_model_v1"
os.makedirs(output_dir, exist_ok=True)

encoder_model.save(os.path.join(output_dir, 'encoder_model.keras'))
decoder_model.save(os.path.join(output_dir, 'decoder_model.keras'))

with open(os.path.join(output_dir, 'article_tokenizer.json'), 'w', encoding='utf-8') as f:
    f.write(json.dumps(article_tokenizer.to_json(), ensure_ascii=False))

with open(os.path.join(output_dir, 'summary_tokenizer.json'), 'w', encoding='utf-8') as f:
    f.write(json.dumps(summary_tokenizer.to_json(), ensure_ascii=False))

max_lengths = {'max_input_len': int(max_input_len), 'max_target_len': int(max_target_len)}
with open(os.path.join(output_dir, 'max_lengths.json'), 'w', encoding='utf-8') as f:
    json.dump(max_lengths, f)

print(f"--- All components saved in '{output_dir}' directory! ---")