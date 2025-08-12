# src/preprocess.py
import os
from music21 import converter, note, chord, stream
import json
from tqdm import tqdm

def midi_to_token_list(midi_path):
    """
    Convert one MIDI file to a list of tokens (notes, chords, rests, durations)
    Token format examples:
        - "NOTE_60_D1.0"   (MIDI pitch 60, duration 1.0 quarterLength)
        - "CHORD_60_64_67_D0.5"
        - "REST_D1.0"
    """
    try:
        score = converter.parse(midi_path)
    except Exception as e:
        print(f"Failed to parse {midi_path}: {e}")
        return []

    parts = score.parts.stream() if hasattr(score, 'parts') else [score.flat]
    tokens = []

    # Flatten and iterate over notes/chords/rests with offset-based ordering
    flat = score.flat.getElementsByClass((note.Note, chord.Chord, note.Rest))
    for element in flat:
        dur = float(element.quarterLength)
        if isinstance(element, note.Note):
            token = f"NOTE_{element.pitch.midi}_D{dur}"
        elif isinstance(element, chord.Chord):
            pitches = "_".join(str(p.midi) for p in element.pitches)
            token = f"CHORD_{pitches}_D{dur}"
        elif isinstance(element, note.Rest):
            token = f"REST_D{dur}"
        else:
            continue
        tokens.append(token)
    return tokens

def build_vocabulary(token_sequences, min_freq=1):
    from collections import Counter
    counter = Counter()
    for seq in token_sequences:
        counter.update(seq)
    vocab = [tok for tok, cnt in counter.items() if cnt >= min_freq]
    vocab = sorted(vocab)
    token_to_idx = {tok: i for i, tok in enumerate(vocab)}
    idx_to_token = {i: tok for tok, i in token_to_idx.items()}
    return token_to_idx, idx_to_token

def save_token_sequences(midi_dir, out_json="tokens.json"):
    midi_files = []
    for root, dirs, files in os.walk(midi_dir):
        for f in files:
            if f.lower().endswith((".mid", ".midi")):
                midi_files.append(os.path.join(root, f))
    all_tokens = []
    for m in tqdm(midi_files, desc="Processing MIDIs"):
        toks = midi_to_token_list(m)
        if toks:
            all_tokens.append(toks)
    token_to_idx, idx_to_token = build_vocabulary(all_tokens)
    obj = {
        "sequences": all_tokens,
        "token_to_idx": token_to_idx,
        "idx_to_token": idx_to_token
    }
    with open(out_json, "w") as f:
        json.dump(obj, f)
    print(f"Saved tokens to {out_json}")
