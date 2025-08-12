# Music Generation with LSTM

Generate MIDI music using an LSTM neural network trained on MIDI files, with automatic audio conversion.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess MIDI Files
Place your MIDI files in the `data/midi/` directory, then run:
```bash
python src/preprocess.py
```

### 3. Train the Model
```bash
python src/train.py --config config.yaml
```

### 4. Generate Music with Audio
```bash
python src/generate.py --model checkpoints/final_model.h5 --out generated_music.mid
```
**Note**: This automatically generates both MIDI and WAV audio files!

## 🎵 Audio Features

### Automatic Audio Conversion
- **MIDI → WAV**: Every generated MIDI file is automatically converted to high-quality audio
- **No External Dependencies**: Uses built-in pretty_midi synthesis
- **High Quality**: 44.1kHz, 16-bit audio output

### Manual Audio Conversion
Convert any MIDI file to audio:
```bash
python src/convert.py input.mid --output ./audio/ --method pretty_midi
```

### Audio Conversion Methods
- **`pretty_midi`** (default): High-quality piano synthesis, no external tools needed
- **`fluidsynth`**: Professional-grade audio with SoundFonts (requires FluidSynth installation)

## 📁 Project Structure
```
musicgen/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── config.yaml           # Configuration (epochs: 20, batch_size: 32)
├── tokens.json           # Preprocessed MIDI tokens
├── data/midi/            # Place your MIDI files here
└── src/                  # Source code
    ├── preprocess.py     # MIDI preprocessing
    ├── dataset.py        # Dataset handling
    ├── model.py          # LSTM model
    ├── utils.py          # Utility functions
    ├── train.py          # Training script
    ├── generate.py       # Music generation + audio
    └── convert.py        # MIDI to audio conversion
```

## ⚙️ Configuration

### Training Settings (Optimized for Speed)
- **Epochs**: 20 (reduced from 100 for faster training)
- **Batch Size**: 32 (optimized for small datasets)
- **Learning Rate**: 0.001

### Generation Settings
- **Length**: 500 tokens
- **Temperature**: 1.0 (balanced creativity)

## 🎯 What You Get

1. **Trained LSTM Model**: Learns musical patterns from your MIDI files
2. **Generated MIDI**: New music in MIDI format
3. **Generated Audio**: High-quality WAV files ready to play
4. **Training Logs**: Monitor training progress with TensorBoard

## 💡 Tips

- **Add More MIDI Files**: More training data = better music generation
- **Adjust Temperature**: Lower = more predictable, Higher = more creative
- **Monitor Training**: Use TensorBoard to watch loss decrease
- **Early Stopping**: Stop training if loss plateaus (usually around 15-20 epochs)

## 🎉 Output Files

After generation, you'll have:
- `generated_music.mid` - MIDI file
- `generated_music.wav` - Audio file (automatically created)
- Both files are ready to use in any music software!

---

**Happy Music Generation! 🎵🎹🎸**
