#@author: Rasmus Nummelin

#The code below is written the puppose of analyzing bird songs from audio files using the BirdNET library. 
#It detects sections of the audio with significant bird activity based on RMS energy levels, 
#processes these sections with BirdNET to identify bird species, and saves the results in a CSV file.

#The code is written with help from ChatGPT.

import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
from birdnetlib import Recording
from birdnetlib.analyzer import Analyzer
import soundfile as sf


# --- Configuration ---
CHUNK_DURATION = 10  # seconds
ENERGY_THRESHOLD = 0.01  # RMS threshold for "bird activity"
SAMPLE_RATE = 48000      # Audiomoth default sample rate
OUTPUT_DIR = "results"

# Coordinates for Norway to limit BirdNET species list
LATITUDE = 60.0
LONGITUDE = 10.0
WEEK = 38  # roughly May, for better species filtering

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Helper: find active sections based on RMS energy ---
def detect_active_sections(y, sr, frame_duration=CHUNK_DURATION, threshold=ENERGY_THRESHOLD):
    frame_length = int(frame_duration * sr)
    num_frames = len(y) // frame_length
    active_sections = []

    for i in range(num_frames):
        start = i * frame_length
        end = start + frame_length
        chunk = y[start:end]
        if len(chunk) < frame_length:
            continue

        rms = np.sqrt(np.mean(chunk ** 2))
        if rms > threshold:
            active_sections.append((start / sr, end / sr))

    return active_sections

# --- Main program ---
def main():
    audio_path = input("Enter path to .wav file: ").strip()

    if not os.path.isfile(audio_path):
        print("File not found.")
        return

    print("Loading audio...")
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

    print("Detecting active bird sections...")
    active_sections = detect_active_sections(y, sr)
    if not active_sections:
        print("No active bird sections detected.")
        return

    print(f"Detected {len(active_sections)} active sections.")

    # Initialize BirdNET analyzer
    analyzer = Analyzer()

    results = []

    print("Analyzing sections with BirdNET...")
    for start, end in tqdm(active_sections):
        tmp_chunk = y[int(start * sr):int(end * sr)]
        tmp_path = "temp_chunk.wav"
        sf.write(tmp_path, tmp_chunk, sr)

        recording = Recording(
            analyzer,
            tmp_path,
            lat=LATITUDE,
            lon=LONGITUDE
        )
        recording.analyze()

        for detection in recording.detections:
            results.append({
                "start_time": start,
                "end_time": end,
                "species": detection["common_name"],
                "confidence": detection["confidence"],
            })

        os.remove(tmp_path)

    if results:
        df = pd.DataFrame(results)
        csv_name = os.path.splitext(os.path.basename(audio_path))[0] + "_birdnet.csv"
        csv_path = os.path.join(OUTPUT_DIR, csv_name)
        df.to_csv(csv_path, index=False)
        print(f"\n✅ Analysis complete! Results saved to: {csv_path}")
    else:
        print("No species detected.")

if __name__ == "__main__":
    main()
