# src/generate.py
import argparse
import yaml
import json
import numpy as np
from tensorflow.keras.models import load_model
from utils import sample_with_temperature
from preprocess import midi_to_token_list
from music21 import stream, note, chord, duration

def tokens_to_midi(tokens, out_midi_path):
    s = stream.Stream()
    for tok in tokens:
        if tok.startswith("NOTE_"):
            # NOTE_{pitch}_D{dur}
            _, rest = tok.split("NOTE_")
            pitch_part, dur_part = rest.split("_D")
            p = int(pitch_part)
            d = float(dur_part)
            n = note.Note(midi=p)
            n.quarterLength = d
            s.append(n)
        elif tok.startswith("CHORD_"):
            # CHORD_{p1_p2...}_D{dur}
            _, rest = tok.split("CHORD_")
            pitches_part, dur_part = rest.split("_D")
            ps = [int(x) for x in pitches_part.split("_")]
            c = chord.Chord(ps)
            c.quarterLength = float(dur_part)
            s.append(c)
        elif tok.startswith("REST_"):
            _, dur_part = tok.split("_D")
            r = note.Rest()
            r.quarterLength = float(dur_part)
            s.append(r)
        elif tok == "<SEP>":
            # optional bar/separator - add a small rest
            r = note.Rest()
            r.quarterLength = 0.25
            s.append(r)
    s.write('midi', fp=out_midi_path)
    return out_midi_path

def generate(config_path, model_path, tokens_json, out_midi):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(tokens_json) as f:
        obj = json.load(f)
    token_to_idx = obj["token_to_idx"]
    idx_to_token = {int(k): v for k, v in obj["idx_to_token"].items()}

    seq_length = cfg["data"]["sequence_length"]
    model = load_model(model_path)
    vocab_size = len(token_to_idx)

    # choose a random seed from token sequences
    sequences = obj["sequences"]
    import random
    seed_seq = random.choice(sequences)
    if len(seed_seq) < seq_length:
        # pad with <SEP>
        seed_seq = (["<SEP>"] * (seq_length - len(seed_seq))) + seed_seq
    seed_encoded = [token_to_idx.get(t, token_to_idx.get("<SEP>")) for t in seed_seq[-seq_length:]]

    generated = []
    cur = seed_encoded.copy()
    length = cfg["generate"]["length"]
    temp = cfg["generate"]["temperature"]

    for i in range(length):
        x = np.array([cur[-seq_length:]])
        preds = model.predict(x, verbose=0)[0]
        ix = sample_with_temperature(preds, temperature=temp)
        token = idx_to_token.get(ix, "<SEP>")
        generated.append(token)
        cur.append(ix)

    midi_path = tokens_to_midi(generated, out_midi)
    print("Generated MIDI:", midi_path)
    
    # Automatically convert to WAV audio
    try:
        from convert import convert_midi_to_audio
        wav_path = convert_midi_to_audio(midi_path, method="pretty_midi")
        if wav_path:
            print(f"🎵 Generated audio: {wav_path}")
        else:
            print("⚠️  Audio conversion failed, but MIDI was generated successfully")
    except Exception as e:
        print(f"⚠️  Audio conversion failed: {e}")
        print("💡 You can manually convert MIDI to audio using: python src/convert.py generated.mid")
    
    return midi_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", required=True, help="path to saved .h5 model")
    parser.add_argument("--tokens", default="tokens.json")
    parser.add_argument("--out", default="generated.mid")
    args = parser.parse_args()
    generate(args.config, args.model, args.tokens, args.out)
