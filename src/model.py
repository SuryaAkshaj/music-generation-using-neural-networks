# src/model.py
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(vocab_size,
                seq_length=64,
                embedding_dim=128,
                rnn_units=512,
                rnn_layers=2,
                dropout=0.3):
    inputs = layers.Input(shape=(seq_length,), dtype="int32", name="inputs")
    x = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, name="embed")(inputs)
    for i in range(rnn_layers):
        return_seq = (i < rnn_layers - 1)
        x = layers.LSTM(rnn_units, return_sequences=return_seq, dropout=dropout, recurrent_dropout=0.0, name=f"lstm_{i+1}")(x)
    x = layers.Dense(rnn_units, activation="relu")(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="outputs")(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="music_lstm")
    return model
