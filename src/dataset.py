# src/dataset.py
import numpy as np
import json
import os
from tensorflow.keras.utils import Sequence

def flatten_sequences(token_sequences):
    # join sequences into a long sequence with a special boundary token if needed
    flattened = []
    for seq in token_sequences:
        flattened.extend(seq + ["<SEP>"])
    return flattened

def encode_sequence(tokens, token_to_idx):
    return [token_to_idx[t] for t in tokens if t in token_to_idx]

def create_training_pairs(encoded, seq_length=64, step=1):
    X = []
    y = []
    for i in range(0, len(encoded) - seq_length, step):
        X.append(encoded[i:i+seq_length])
        y.append(encoded[i+seq_length])
    return np.array(X, dtype=np.int32), np.array(y, dtype=np.int32)

class MidiSequence(Sequence):
    def __init__(self, X, y, batch_size=64, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(X))
        self.on_epoch_end()

    def __len__(self):
        return (len(self.X) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, idx):
        batch_idx = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        return self.X[batch_idx], self.y[batch_idx]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

def build_dataset_from_tokens(json_path, seq_length=64, step=1):
    with open(json_path, "r") as f:
        obj = json.load(f)
    sequences = obj["sequences"]
    token_to_idx = obj["token_to_idx"]
    flattened = flatten_sequences(sequences)
    encoded = encode_sequence(flattened, token_to_idx)
    X, y = create_training_pairs(encoded, seq_length=seq_length, step=step)
    return X, y, token_to_idx, obj["idx_to_token"]
