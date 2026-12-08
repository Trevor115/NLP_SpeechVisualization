"""
main.py
Speech Visualization Assignment
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


# -----------------------------
# SETTINGS
# -----------------------------
AUDIO_FILE = "speech.wav"


# -----------------------------
# LOAD AUDIO
# -----------------------------
def load_audio(file_path):
    """
    Load an audio file.

    Returns:
    - y: audio signal
    - sr: sample rate
    """

    # Use librosa to load the audio file
    y, sr = librosa.load(file_path, sr=None)
    return y, sr


# -----------------------------
# PLOT WAVEFORM
# -----------------------------
def plot_waveform(y, sr):
    """
    Plot the waveform of the audio signal.
    """

    # Create a figure
    plt.figure(figsize=(10, 4))

    # Plot waveform using librosa.display
    librosa.display.waveshow(y, sr=sr)

    # Add title
    plt.title("Waveform")

    # Label x-axis (time)
    plt.xlabel("Time (seconds)")

    # Label y-axis (amplitude)
    plt.ylabel("Amplitude")

    # Adjust layout
    plt.tight_layout()

    # Save the figure as waveform.png
    plt.savefig("waveform.png")

    # Show the plot
    plt.show()


# -----------------------------
# PLOT SPECTROGRAM
# -----------------------------
def plot_spectrogram(y, sr):
    """
    Generate and plot a spectrogram.
    """

    # Compute Short-Time Fourier Transform (STFT)
    S = np.abs(librosa.stft(y))

    # Convert amplitude to decibels
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    # Create a figure
    plt.figure(figsize=(10, 4))

    # Display spectrogram
    librosa.display.specshow(
        S_db,
        sr=sr,
        x_axis="time",
        y_axis="hz"
    )
    # Add title
    plt.title("Spectrogram")

    # Label axes
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")

    # Add color bar
    plt.colorbar(format="%+2.0f dB")

    # Adjust layout
    plt.tight_layout()

    # Save the figure as spectrogram.png
    plt.savefig("spectrogram.png")

    # Show the plot
    plt.show()


# -----------------------------
# MAIN
# -----------------------------
def main():
    print("Loading audio file...")

    try:
        # Call load_audio()
        y, sr = load_audio(AUDIO_FILE)
    except Exception:
        print(f"ERROR: Could not load {AUDIO_FILE}")
        return

    print(f"Sample rate: {sr}")

    # Calculate and print audio length in seconds
    length = len(y) / sr
    print(f"Audio length: {length:.2f} seconds")

    print("\nGenerating waveform...")
    plot_waveform(y, sr)

    print("Generating spectrogram...")
    plot_spectrogram(y, sr)

    print("\nDone! Your images should be saved.")


if __name__ == "__main__":
    main()