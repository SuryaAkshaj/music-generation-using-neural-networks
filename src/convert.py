# src/convert.py
import subprocess
import os
import argparse
import pretty_midi
import soundfile as sf

def midi_to_wav_fluidsynth(midi_path, wav_out, soundfont):
    """
    Convert MIDI to WAV using FluidSynth (high quality, requires FluidSynth installation)
    """
    if not os.path.exists(soundfont):
        raise FileNotFoundError(f"SoundFont not found: {soundfont}")
    # call fluidsynth: fluidsynth -ni soundfont.sf2 input.mid -F output.wav -r 44100
    cmd = ["fluidsynth", "-ni", soundfont, midi_path, "-F", wav_out, "-r", "44100"]
    subprocess.check_call(cmd)
    return wav_out

def midi_to_wav_prettymidi(midi_path, wav_out):
    """
    Convert MIDI to WAV using pretty_midi (basic piano sound, no external dependencies)
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        audio = pm.synthesize(fs=44100)  # Use synthesize instead of fluidsynth
        sf.write(wav_out, audio, 44100)
        print(f"✅ Converted {midi_path} to {wav_out} using pretty_midi")
        return wav_out
    except Exception as e:
        print(f"❌ Error converting with pretty_midi: {e}")
        return None

def midi_to_wav_simple(midi_path, wav_out):
    """
    Simple MIDI to WAV conversion using pretty_midi (fallback method)
    """
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        # Generate simple piano-like audio
        audio = pm.synthesize(fs=44100)
        sf.write(wav_out, audio, 44100)
        print(f"✅ Converted {midi_path} to {wav_out} using simple synthesis")
        return wav_out
    except Exception as e:
        print(f"❌ Error in simple conversion: {e}")
        return None

def convert_midi_to_audio(midi_path, output_dir="./", method="auto"):
    """
    Convert MIDI file to audio using the best available method
    """
    if not os.path.exists(midi_path):
        print(f"❌ MIDI file not found: {midi_path}")
        return None
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate output filename
    base_name = os.path.splitext(os.path.basename(midi_path))[0]
    wav_out = os.path.join(output_dir, f"{base_name}.wav")
    
    print(f"🎵 Converting {midi_path} to audio...")
    
    if method == "fluidsynth":
        # Try FluidSynth if specified
        soundfont = "C:/Windows/System32/drivers/etc/general.sf2"  # Windows default
        if os.path.exists(soundfont):
            try:
                return midi_to_wav_fluidsynth(midi_path, wav_out, soundfont)
            except Exception as e:
                print(f"❌ FluidSynth failed: {e}")
                print("🔄 Falling back to pretty_midi...")
        else:
            print("❌ SoundFont not found, falling back to pretty_midi...")
    
    # Default to pretty_midi method
    return midi_to_wav_prettymidi(midi_path, wav_out)

def main():
    parser = argparse.ArgumentParser(description="Convert MIDI files to audio")
    parser.add_argument("midi_file", help="Path to MIDI file")
    parser.add_argument("--output", "-o", default="./", help="Output directory (default: current)")
    parser.add_argument("--method", "-m", choices=["auto", "fluidsynth", "pretty_midi"], 
                       default="auto", help="Conversion method")
    
    args = parser.parse_args()
    
    result = convert_midi_to_audio(args.midi_file, args.output, args.method)
    
    if result:
        print(f"🎉 Audio conversion successful: {result}")
    else:
        print("❌ Audio conversion failed")

if __name__ == "__main__":
    main()
