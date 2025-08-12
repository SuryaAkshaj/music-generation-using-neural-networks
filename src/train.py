# src/train.py
import os
import yaml
import argparse
import tensorflow as tf
from datetime import datetime
from dataset import build_dataset_from_tokens, MidiSequence
from model import build_model

def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    seq_length = cfg["data"]["sequence_length"]
    step = cfg["data"].get("step", 1)
    X, y, token_to_idx, idx_to_token = build_dataset_from_tokens("tokens.json", seq_length=seq_length, step=step)

    vocab_size = len(token_to_idx)
    print("vocab size:", vocab_size)
    batch_size = cfg["train"]["batch_size"]
    dataset = MidiSequence(X, y, batch_size=batch_size)

    model = build_model(vocab_size=vocab_size,
                        seq_length=seq_length,
                        embedding_dim=cfg["model"]["embedding_dim"],
                        rnn_units=cfg["model"]["rnn_units"],
                        rnn_layers=cfg["model"]["rnn_layers"],
                        dropout=cfg["model"]["dropout"])

    optimizer = tf.keras.optimizers.Adam(learning_rate=cfg["train"]["learning_rate"])
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    checkpoint_dir = cfg["train"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_template = os.path.join(checkpoint_dir, "cp-{epoch:02d}-{loss:.4f}.h5")
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(ckpt_template, monitor='loss', save_best_only=False, save_weights_only=False, verbose=1)
    log_dir = os.path.join(cfg["train"]["log_dir"], datetime.now().strftime("%Y%m%d-%H%M%S"))
    tensorboard_cb = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

    model.summary()

    model.fit(dataset, epochs=cfg["train"]["epochs"], callbacks=[checkpoint_cb, tensorboard_cb])

    final_path = os.path.join(checkpoint_dir, "final_model.h5")
    model.save(final_path)
    print("Saved final model to", final_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args.config)
