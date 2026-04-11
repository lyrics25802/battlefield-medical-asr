# @title
print("🎯 Battlefield Medical Speech Recognition Project")
print("="*60)

# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

print("\n✅ Google Drive mounted!")
print("   Your Drive files are available at: /content/drive/MyDrive/")

# 2. Check project directory
import os

# Your project path in Drive
project_path = "/content/drive/MyDrive/battlefield_project"


# 4. Set working directory
os.chdir(project_path)
print(f"\n📂 Changed working directory to: {os.getcwd()}")

# 5. Verify audio files (supports 5 speakers and weather noise)
print("\n" + "="*60)
print("🔍 Verifying audio files (5 speakers, all noise types)...")
print("="*60)

def verify_audio_files():
    """Verify audio files (supports 5 speakers and all noise types)"""
    import librosa
    import glob

    # Check speaker directories
    speaker_dirs = ["test_rachel", "test_adam","test_alice","test_nina","test_victor"]  # Added second speaker directory
    all_speech_files = []

    for speaker_dir in speaker_dirs:
        if os.path.exists(speaker_dir):
            # Find all french_*.wav files
            speech_files = sorted(glob.glob(f"{speaker_dir}/french_*.wav"))
            speech_files = [os.path.basename(f) for f in speech_files]

            print(f"\n{speaker_dir}: {len(speech_files)} speech files found")

            # Check file number continuity
            if speech_files:
                file_numbers = []
                for f in speech_files:
                    if f.startswith('french_') and f.endswith('.wav'):
                        try:
                            num = int(f.replace('french_', '').replace('.wav', ''))
                            file_numbers.append(num)
                        except:
                            pass

                if file_numbers:
                    min_num = min(file_numbers)
                    max_num = max(file_numbers)
                    print(f"  File range: french_{min_num:02d}.wav to french_{max_num:02d}.wav")

                    # Check sample file
                    sample_file = os.path.join(speaker_dir, speech_files[0])
                    try:
                        y, sr = librosa.load(sample_file, sr=None, duration=1)
                        print(f"  ✅ Sample: {sr} Hz, {len(y)/sr:.2f}s")
                    except Exception as e:
                        print(f"  ❌ Error loading sample: {e}")

            all_speech_files.extend(speech_files)
        else:
            print(f"\n❌ Directory not found: {speaker_dir}")

    print(f"\n📊 Total speech files: {len(all_speech_files)}")

    # Check battlefield noises (supports all noise types)
    noise_dir = "battlefield_noises"
    if os.path.exists(noise_dir):
        noise_files = [f for f in os.listdir(noise_dir) if f.endswith('.wav')]

        # Categorize noise types
        categories = {
            "weapon": ["gunfire", "explosion", "gun", "explosion"],
            "weather": ["rain", "wind", "storm", "weather", "thunder"],
            "helicopter": ["helicopter", "chopper", "rotor", "helo"],
            "background": ["crowd", "background", "people", "voices", "commotion"],
            "radio": ["radio", "static", "comm"],
            "ambient": ["ambient", "background", "environment"]
        }

        noise_stats = {category: [] for category in categories}

        print(f"\nBattlefield noise files found: {len(noise_files)}")

        for noise_file in noise_files:
            filepath = os.path.join(noise_dir, noise_file)
            try:
                y, sr = librosa.load(filepath, sr=None, duration=2)
                file_lower = noise_file.lower()

                # Categorize with emoji
                emoji = "  "
                for category, keywords in categories.items():
                    for keyword in keywords:
                        if keyword in file_lower:
                            noise_stats[category].append(noise_file)
                            if category == "weather":
                                emoji = "🌧️ "
                            elif category == "helicopter":
                                emoji = "🚁 "
                            elif category == "background":
                                emoji = "👥 "
                            elif category == "weapon":
                                emoji = "💥 "
                            elif category == "radio":
                                emoji = "📻 "
                            break
                    if emoji != "  ":
                        break

                print(f"  {emoji}{noise_file}: {len(y)/sr:.2f}s, {sr} Hz")
            except Exception as e:
                print(f"  ❌ Error loading {noise_file}: {e}")

        # Display category statistics
        print(f"\n📊 Noise Categories:")
        for category, files in noise_stats.items():
            if files:
                if category == "weather":
                    emoji = "🌧️ "
                elif category == "helicopter":
                    emoji = "🚁 "
                elif category == "background":
                    emoji = "👥 "
                elif category == "weapon":
                    emoji = "💥 "
                elif category == "radio":
                    emoji = "📻 "
                else:
                    emoji = "   "

                print(f"  {emoji}{category}: {len(files)} files")
                for f in files[:2]:  # Show first 2 files
                    print(f"     - {f}")
                if len(files) > 2:
                    print(f"     ... and {len(files)-2} more")

        # Check for missing important noise types
        missing = []
        if len(noise_stats["helicopter"]) == 0:
            missing.append("helicopter noises")
        if len(noise_stats["background"]) == 0:
            missing.append("background voices")
        if len(noise_stats["weather"]) == 0:
            missing.append("weather noises")

        if missing:
            print(f"\n⚠️  Missing recommended noises: {', '.join(missing)}")
            print("   Consider adding: helicopter.wav, crowd_voices.wav, weather.wav")
    else:
        print(f"\n❌ Directory not found: {noise_dir}")

verify_audio_files()

# 6. Create data processing code (supports 5 speakers and all noise types)
print("\n" + "="*60)
print("💾 Creating processing script for 5 speakers + all noise types...")
print("="*60)

# @title Enhanced Battlefield Data Generator with Improved SNR Control
print("🎯 Enhanced Battlefield Medical Speech Recognition Project")
print("="*60)

# ... [Previous code remains unchanged until the processing script section] ...

# Add before creating the file
import shutil

# Clean old files
if os.path.exists("augmented_speech"):
    shutil.rmtree("augmented_speech")
if os.path.exists("final_dataset"):
    shutil.rmtree("final_dataset")

# Ensure directories exist
os.makedirs("augmented_speech", exist_ok=True)
os.makedirs("final_dataset", exist_ok=True)

print("✅ Cleaned old directories and created fresh ones")
# Create enhanced data processing code
enhanced_processing_code = '''
import os
import numpy as np
import librosa
import soundfile as sf
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import warnings
from scipy import signal
warnings.filterwarnings('ignore')

print("🎯 Starting ENHANCED data processing with improved SNR control...")

# Optimized configuration parameters
ENHANCED_CONFIG = {
    "input_speech_dirs": ["test_rachel", "test_adam", "test_alice","test_nina","test_victor"],
    "input_noise_dir": "battlefield_noises",
    "output_augmented_dir": "augmented_speech",
    "output_final_dir": "final_dataset",
    "sample_rate": 16000,

    # Speed configuration - adjusted based on your experimental results
    "speed_factors": [0.9, 0.95, 1.0, 1.05, 1.1],  # Added more intermediate values

    # Scene configuration
    "scenes": ["light", "medium", "heavy"],

    # SNR configuration - optimized distribution
    "snr_levels": [-10, -7, -5, -3, 0, 3, 5, 7, 10],  # More granular

    # Noise type probabilities - adjusted based on your WER results
    "weather_probability": 0.3,
    "helicopter_probability": 0.4,  # Increased helicopter probability (hardest to handle)
    "background_voices_probability": 0.3,
    "weapon_probability": 0.25,
    "radio_probability": 0.2,

    "peak_limit": 0.95,

    # Dynamic noise intensity configuration - optimized for different SNRs
    "dynamic_intensity": {
        -10: 2.0,   # Negative SNRs need stronger noise
        -7: 1.8,
        -5: 1.5,    # Targeting the SNR-5dB issue you discovered
        -3: 1.2,
        0: 1.0,
        3: 0.8,
        5: 0.6,     # Targeting the SNR+5dB issue you discovered
        7: 0.5,
        10: 0.4
    }
}

def calculate_snr(speech, noise):
    """Calculate actual SNR"""
    speech_power = np.mean(speech ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power < 1e-10:
        return float('inf')
    return 10 * np.log10(speech_power / noise_power)

def adjust_to_target_snr(speech, noise, target_snr_db, use_rms=False):
    """Improved SNR adjustment function - more precise control"""
    # Ensure consistent length
    min_len = min(len(speech), len(noise))
    if min_len == 0:
        return np.zeros_like(speech)

    speech = speech[:min_len]
    noise = noise[:min_len]

    # Calculate speech power (RMS)
    if use_rms:
        speech_power = np.sqrt(np.mean(speech ** 2))
        if speech_power < 1e-10:
            return noise

        # Target noise RMS
        target_noise_rms = speech_power / (10 ** (target_snr_db / 20.0))

        # Current noise RMS
        current_noise_rms = np.sqrt(np.mean(noise ** 2))
        if current_noise_rms < 1e-10:
            # Create noise matching target SNR
            noise = np.random.randn(min_len) * target_noise_rms
        else:
            # Adjust gain
            gain = target_noise_rms / current_noise_rms
            noise = noise * gain
    else:
        # Traditional power method (backward compatible)
        speech_power = np.mean(speech ** 2)
        if speech_power < 1e-10:
            return noise

        # Linear value of target SNR
        target_snr_linear = 10 ** (target_snr_db / 10.0)

        # Current noise power
        noise_power = np.mean(noise ** 2)

        if noise_power > 0:
            # Calculate required noise power
            target_noise_power = speech_power / target_snr_linear

            # Calculate gain
            gain = np.sqrt(target_noise_power / noise_power)
            noise = noise * gain
        else:
            # Create noise
            target_noise_power = speech_power / target_snr_linear
            noise = np.random.randn(min_len) * np.sqrt(target_noise_power)

    return noise

def load_and_categorize_noise(noise_dir, sample_rate):
    """Load and categorize noise files"""
    noises = {}

    if not os.path.exists(noise_dir):
        print(f"⚠️  Noise directory not found: {noise_dir}")
        return noises

    # Detailed category definitions
    categories = {
        "helicopter": ["helicopter", "chopper", "rotor", "helo", "apache", "blackhawk"],
        "weather": ["rain", "wind", "storm", "weather", "thunder", "heavyrain", "strongwind"],
        "weapon": ["gunfire", "explosion", "gun", "shot", "rifle", "artillery", "mortar"],
        "background": ["crowd", "background", "people", "voices", "commotion", "talking", "shouting"],
        "radio": ["radio", "static", "comm", "walkie", "transmission", "interference"],
        "vehicle": ["engine", "vehicle", "tank", "truck", "armor"],
        "misc": ["ambient", "environment", "battle", "warzone"]
    }

    for filename in os.listdir(noise_dir):
        if filename.endswith('.wav'):
            filepath = os.path.join(noise_dir, filename)
            try:
                noise, sr = librosa.load(filepath, sr=sample_rate)

                # Categorize
                file_lower = filename.lower()
                category = "misc"

                for cat, keywords in categories.items():
                    if any(keyword in file_lower for keyword in keywords):
                        category = cat
                        break

                if category not in noises:
                    noises[category] = []

                noises[category].append({
                    "name": filename,
                    "data": noise,
                    "duration": len(noise)/sr,
                    "rms": np.sqrt(np.mean(noise ** 2))
                })

            except Exception as e:
                print(f"⚠️  Failed to load {filename}: {e}")

    # Print loading statistics
    print(f"Loaded noise categories:")
    for cat, items in noises.items():
        print(f"  {cat}: {len(items)} files")

    return noises

def create_enhanced_helicopter_noise(duration_seconds, intensity, sample_rate):
    """Create enhanced helicopter noise - based on the most challenging noise type you identified"""
    samples = int(duration_seconds * sample_rate)
    t = np.linspace(0, duration_seconds, samples)

    # Main rotor frequency
    main_rotor_freq = 12 + 3 * np.sin(2 * np.pi * 0.15 * t)

    # Tail rotor frequency (higher frequency)
    tail_rotor_freq = 90 + 15 * np.sin(2 * np.pi * 0.2 * t)

    # Engine sound
    engine_freq = 85 + 10 * np.sin(2 * np.pi * 0.1 * t)

    # Build composite helicopter sound
    helicopter = np.zeros(samples)

    # 1. Main rotor - low frequency rumble
    main_rotor = 0.7 * np.sin(2 * np.pi * main_rotor_freq * t)
    # Add harmonics
    main_rotor += 0.4 * np.sin(2 * np.pi * 2 * main_rotor_freq * t)
    main_rotor += 0.2 * np.sin(2 * np.pi * 3 * main_rotor_freq * t)

    # 2. Tail rotor - high frequency whine
    tail_rotor = 0.5 * np.sin(2 * np.pi * tail_rotor_freq * t)
    # Pulse characteristics
    tail_pulse = signal.sawtooth(2 * np.pi * 0.8 * t, width=0.3)
    tail_rotor *= (0.8 + 0.2 * tail_pulse)

    # 3. Engine - mid frequency
    engine = 0.6 * np.sin(2 * np.pi * engine_freq * t)
    engine *= (1 + 0.3 * np.sin(2 * np.pi * 2.5 * t))  # Pulsing effect

    # 4. Doppler effect simulation (if helicopter flies by)
    if np.random.random() > 0.5:
        doppler = np.linspace(1.2, 0.8, samples)
        main_rotor = main_rotor * doppler
        tail_rotor = tail_rotor * doppler

    # Combine all components
    helicopter = (main_rotor + tail_rotor + engine) * intensity

    # Add random pulses (rotor blade passing sound)
    for _ in range(np.random.randint(3, 8)):
        pos = np.random.randint(0, samples - int(0.02 * sample_rate))
        length = int(0.01 * sample_rate)
        blade_pass = np.exp(-np.linspace(0, 30, length)) * np.random.randn(length)
        if pos + length < samples:
            helicopter[pos:pos+length] += blade_pass * 0.5 * intensity

    # Add broadband noise
    broadband = np.random.randn(samples) * 0.3 * intensity
    helicopter += broadband

    # Low-pass filtering to simulate distance
    if intensity < 0.7:
        cutoff = 2000 + 1000 * intensity
        b, a = signal.butter(4, cutoff/(sample_rate/2), 'low')
        helicopter = signal.filtfilt(b, a, helicopter)

    return helicopter

def create_scene_noise(duration_seconds, scene_type, target_snr, sample_rate, loaded_noises):
    """Create scene noise combining loaded noises and generated noises"""
    samples = int(duration_seconds * sample_rate)

    # Base noise level
    if scene_type == "light":
        base_level = 0.3
        complexity = 0.4
    elif scene_type == "medium":
        base_level = 0.6
        complexity = 0.7
    else:  # heavy
        base_level = 1.0
        complexity = 1.0

    # Dynamically adjust base noise intensity based on SNR
    intensity_factor = ENHANCED_CONFIG["dynamic_intensity"].get(
        target_snr, 1.0
    )
    base_level *= intensity_factor

    # Initialize noise
    total_noise = np.zeros(samples)

    # 1. Prioritize using loaded real noise files
    used_real_noise = False

    # Helicopter noise (prioritize real files)
    if "helicopter" in loaded_noises and loaded_noises["helicopter"]:
        if np.random.random() < ENHANCED_CONFIG["helicopter_probability"] * complexity:
            heli_noise = np.random.choice(loaded_noises["helicopter"])
            heli_data = heli_noise["data"]

            # Adjust length
            if len(heli_data) > samples:
                start = np.random.randint(0, len(heli_data) - samples)
                heli_data = heli_data[start:start+samples]
            elif len(heli_data) < samples:
                # Loop or pad
                repeats = int(np.ceil(samples / len(heli_data)))
                heli_data = np.tile(heli_data, repeats)[:samples]

            total_noise += heli_data * base_level * 0.8
            used_real_noise = True

    # If no real helicopter noise used, generate synthetic
    if not used_real_noise and np.random.random() < ENHANCED_CONFIG["helicopter_probability"] * complexity:
        heli_intensity = base_level * (0.7 + 0.3 * np.random.random())
        heli_noise = create_enhanced_helicopter_noise(duration_seconds, heli_intensity, sample_rate)
        total_noise += heli_noise

    # 2. Add other real noises
    noise_categories = ["weather", "weapon", "background", "radio", "vehicle"]

    for category in noise_categories:
        prob_attr = f"{category}_probability"
        if hasattr(ENHANCED_CONFIG, prob_attr):
            prob = getattr(ENHANCED_CONFIG, prob_attr)
        else:
            prob = 0.2

        if category in loaded_noises and loaded_noises[category]:
            if np.random.random() < prob * complexity:
                selected_noise = np.random.choice(loaded_noises[category])
                noise_data = selected_noise["data"]

                # Adjust length
                if len(noise_data) > samples:
                    start = np.random.randint(0, len(noise_data) - samples)
                    noise_data = noise_data[start:start+samples]
                elif len(noise_data) < samples:
                    repeats = int(np.ceil(samples / len(noise_data)))
                    noise_data = np.tile(noise_data, repeats)[:samples]

                # Random gain
                gain = 0.3 + 0.7 * np.random.random()
                total_noise += noise_data * base_level * gain

    # 3. Add base ambient noise
    ambient = np.random.randn(samples) * 0.2 * base_level
    # Low frequency rumble
    rumble = np.sin(2 * np.pi * 45 * np.linspace(0, duration_seconds, samples))
    rumble += 0.3 * np.sin(2 * np.pi * 90 * np.linspace(0, duration_seconds, samples))
    ambient += rumble * 0.3 * base_level

    total_noise += ambient

    # 4. Add impulse noises (weapons, explosions, etc.)
    if scene_type != "light" and np.random.random() < 0.4:
        for _ in range(np.random.randint(1, 4)):
            pos = np.random.randint(0, samples - int(0.5 * sample_rate))
            length = int(0.1 * sample_rate + np.random.random() * 0.3 * sample_rate)

            if category == "weapon" and "weapon" in loaded_noises and loaded_noises["weapon"]:
                # Use real weapon sounds
                weapon = np.random.choice(loaded_noises["weapon"])
                burst = weapon["data"][:min(length, len(weapon["data"]))]
            else:
                # Generate synthetic explosion
                burst = np.random.randn(length) * np.exp(-np.linspace(0, 15, length))

            if pos + len(burst) < samples:
                burst_gain = 0.5 + np.random.random() * 0.5
                total_noise[pos:pos+len(burst)] += burst * burst_gain * base_level

    return total_noise

def main_enhanced_processing():
    """Main processing function - enhanced version"""
    print("\\n🚀 Starting ENHANCED battlefield data processing")
    print("="*60)

    # 1. Check input files
    print("\\n1. Checking input files...")
    all_speech_files = []

    for speaker_dir in ENHANCED_CONFIG["input_speech_dirs"]:
        if not os.path.exists(speaker_dir):
            print(f"  ❌ Directory not found: {speaker_dir}")
            continue

        files_found = 0
        for i in range(1, 51):
            filename = f"french_{i:02d}.wav"
            filepath = os.path.join(speaker_dir, filename)
            if os.path.exists(filepath):
                all_speech_files.append({
                    "num": i,
                    "path": filepath,
                    "speaker": speaker_dir.replace("test_", ""),
                    "speaker_dir": speaker_dir
                })
                files_found += 1

        print(f"  ✅ {speaker_dir}: {files_found} files")

    if not all_speech_files:
        print("❌ No speech files found!")
        return

    # 2. Create output directories
    print("\\n2. Creating output directories...")
    os.makedirs(ENHANCED_CONFIG["output_augmented_dir"], exist_ok=True)
    os.makedirs(ENHANCED_CONFIG["output_final_dir"], exist_ok=True)

    # 3. Load noise files
    print("\\n3. Loading noise files...")
    loaded_noises = load_and_categorize_noise(
        ENHANCED_CONFIG["input_noise_dir"],
        ENHANCED_CONFIG["sample_rate"]
    )

    # 4. Speed augmentation
    print("\\n4. Speed augmentation...")
    metadata_speed = []

    for item in tqdm(all_speech_files, desc="Speed augmenting"):
        try:
            audio, sr = librosa.load(item["path"], sr=ENHANCED_CONFIG["sample_rate"])

            for speed in ENHANCED_CONFIG["speed_factors"]:
                if speed == 1.0:
                    augmented = audio.copy()
                else:
                    augmented = librosa.effects.time_stretch(audio, rate=speed)

                output_name = f"speech_{item['num']:02d}_{item['speaker']}_speed{speed:.2f}.wav"
                output_path = os.path.join(ENHANCED_CONFIG["output_augmented_dir"], output_name)
                sf.write(output_path, augmented, sr)

                metadata_speed.append({
                    "file_num": item["num"],
                    "speaker_id": item["speaker"],
                    "speed_factor": speed,
                    "augmented_file": output_name,
                    "duration": len(augmented)/sr,
                    "original_path": item["path"]
                })
        except Exception as e:
            print(f"⚠️  Error processing {item['path']}: {e}")

    print(f"  Created {len(metadata_speed)} augmented files")

    # 5. Mixing processing (with precise SNR control)
    print("\\n5. Mixing speech with battlefield noise (enhanced SNR control)...")
    metadata_final = []
    snr_accuracy_data = []

    total_combinations = len(metadata_speed) * len(ENHANCED_CONFIG["scenes"]) * len(ENHANCED_CONFIG["snr_levels"])
    print(f"  Processing {total_combinations} total combinations")

    for item in tqdm(metadata_speed, desc="Processing scenes and SNR"):
        try:
            # Load speed-augmented audio
            audio_path = os.path.join(ENHANCED_CONFIG["output_augmented_dir"], item["augmented_file"])
            speech_audio, sr = librosa.load(audio_path, sr=ENHANCED_CONFIG["sample_rate"])
            duration = len(speech_audio) / sr

            for scene in ENHANCED_CONFIG["scenes"]:
                for target_snr in ENHANCED_CONFIG["snr_levels"]:
                    try:
                        # Create scene noise
                        scene_noise = create_scene_noise(
                            duration, scene, target_snr, sr, loaded_noises
                        )

                        # Ensure consistent length
                        min_len = min(len(speech_audio), len(scene_noise))
                        speech = speech_audio[:min_len]
                        noise = scene_noise[:min_len]

                        # Precisely adjust SNR
                        adjusted_noise = adjust_to_target_snr(speech, noise, target_snr, use_rms=True)

                        # Mix
                        mixed = speech + adjusted_noise

                        # Calculate actual SNR
                        actual_snr = calculate_snr(speech, adjusted_noise)

                        # Record SNR accuracy
                        snr_accuracy_data.append({
                            "target_snr": target_snr,
                            "actual_snr": actual_snr,
                            "error": actual_snr - target_snr,
                            "scene": scene,
                            "speed": item["speed_factor"]
                        })

                        # Prevent clipping
                        peak = np.max(np.abs(mixed))
                        if peak > ENHANCED_CONFIG["peak_limit"]:
                            mixed = mixed * ENHANCED_CONFIG["peak_limit"] / peak

                        # Build noise tags
                        noise_tags = []

                        # Determine noise types (based on loaded noises)
                        noise_types_in_scene = []
                        if "helicopter" in loaded_noises and len(loaded_noises["helicopter"]) > 0:
                            if np.random.random() < ENHANCED_CONFIG["helicopter_probability"]:
                                noise_types_in_scene.append("heli")

                        if "weather" in loaded_noises and len(loaded_noises["weather"]) > 0:
                            if np.random.random() < ENHANCED_CONFIG["weather_probability"]:
                                noise_types_in_scene.append("weather")

                        if "weapon" in loaded_noises and len(loaded_noises["weapon"]) > 0:
                            if np.random.random() < ENHANCED_CONFIG["weapon_probability"]:
                                noise_types_in_scene.append("weapon")

                        if "background" in loaded_noises and len(loaded_noises["background"]) > 0:
                            if np.random.random() < ENHANCED_CONFIG["background_voices_probability"]:
                                noise_types_in_scene.append("bgvoice")

                        # Generate output filename
                        noise_tag = "_".join(noise_types_in_scene[:2]) if noise_types_in_scene else "clean"

                        output_name = f"final_{item['file_num']:02d}_{item['speaker_id']}_sp{item['speed_factor']:.2f}_{scene}_{noise_tag}_snr{target_snr}.wav"
                        output_path = os.path.join(ENHANCED_CONFIG["output_final_dir"], output_name)
                        sf.write(output_path, mixed, sr)

                        # Record metadata
                        metadata_final.append({
                            "file": output_name,
                            "speech_num": item["file_num"],
                            "speaker": item["speaker_id"],
                            "speed_factor": item["speed_factor"],
                            "scene": scene,
                            "target_snr": target_snr,
                            "actual_snr": round(actual_snr, 2),
                            "snr_error": round(actual_snr - target_snr, 2),
                            "duration": len(mixed)/sr,
                            "peak": round(np.max(np.abs(mixed)), 4),
                            "has_helicopter": "heli" in noise_types_in_scene,
                            "has_weather": "weather" in noise_types_in_scene,
                            "has_weapon": "weapon" in noise_types_in_scene,
                            "has_background": "bgvoice" in noise_types_in_scene,
                            "noise_types": ",".join(noise_types_in_scene)
                        })

                    except Exception as e:
                        print(f"⚠️  Error processing SNR {target_snr} for {item['augmented_file']}: {e}")
                        continue

        except Exception as e:
            print(f"⚠️  Error processing {item['augmented_file']}: {e}")
            continue

    print(f"\\n✅ Created {len(metadata_final)} final battlefield samples")

    # 6. SNR accuracy analysis
    print("\\n📊 Enhanced SNR Accuracy Report:")
    print("-"*60)

    # Group analysis by target SNR
    df_snr = pd.DataFrame(snr_accuracy_data)

    if len(df_snr) > 0:
        for target_snr in sorted(ENHANCED_CONFIG["snr_levels"]):
            subset = df_snr[df_snr["target_snr"] == target_snr]
            if len(subset) > 0:
                avg_actual = subset["actual_snr"].mean()
                std_actual = subset["actual_snr"].std()
                avg_error = subset["error"].mean()
                std_error = subset["error"].std()

                # Accuracy assessment
                error_magnitude = abs(avg_error)
                if error_magnitude < 1.0:
                    status = "✅ Excellent"
                    color = "green"
                elif error_magnitude < 2.0:
                    status = "⚠️  Good"
                    color = "yellow"
                elif error_magnitude < 3.0:
                    status = "⚠️  Acceptable"
                    color = "orange"
                else:
                    status = "❌ Needs improvement"
                    color = "red"

                print(f"  Target SNR {target_snr:3d} dB:")
                print(f"    Actual: {avg_actual:6.1f} ± {std_actual:.1f} dB")
                print(f"    Error:  {avg_error:6.1f} ± {std_error:.1f} dB")
                print(f"    Status: {status}")
                print()

        # Focus on problematic SNRs
        problem_snrs = [-5, 5]  # Based on your test results
        print("\\n🎯 Focusing on problematic SNR levels (from your results):")
        for snr in problem_snrs:
            if snr in ENHANCED_CONFIG["snr_levels"]:
                subset = df_snr[df_snr["target_snr"] == snr]
                if len(subset) > 0:
                    avg_error = subset["error"].mean()
                    print(f"  SNR {snr:3d} dB: Average error = {avg_error:.1f} dB")

                    # Check if within acceptable range
                    if abs(avg_error) < 2.0:
                        print(f"    ✅ Good - should improve performance")
                    else:
                        print(f"    ⚠️  May still need adjustment")

    # 7. Save metadata and statistics
    print("\\n6. Saving enhanced metadata and statistics...")
    pd.DataFrame(metadata_speed).to_csv("metadata_speed_enhanced.csv", index=False)
    pd.DataFrame(metadata_final).to_csv("metadata_final_enhanced.csv", index=False)

    # Additional statistics
    stats = {
        "total_input_files": len(all_speech_files),
        "total_augmented_files": len(metadata_speed),
        "total_final_samples": len(metadata_final),
        "snr_levels_used": ENHANCED_CONFIG["snr_levels"],
        "speed_factors_used": ENHANCED_CONFIG["speed_factors"],
        "scenes_used": ENHANCED_CONFIG["scenes"],
        "snr_accuracy": {
            "mean_error": float(df_snr["error"].mean()) if len(df_snr) > 0 else 0,
            "std_error": float(df_snr["error"].std()) if len(df_snr) > 0 else 0,
            "max_error": float(df_snr["error"].abs().max()) if len(df_snr) > 0 else 0
        },
        "noise_type_distribution": {
            "helicopter": sum(m["has_helicopter"] for m in metadata_final),
            "weather": sum(m["has_weather"] for m in metadata_final),
            "weapon": sum(m["has_weapon"] for m in metadata_final),
            "background": sum(m["has_background"] for m in metadata_final)
        }
    }

    import json
    with open("processing_stats_enhanced.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\\n📊 Enhanced Processing Statistics:")
    print("-"*60)
    print(f"  Total input speech files: {stats['total_input_files']}")
    print(f"  Speed-augmented files: {stats['total_augmented_files']}")
    print(f"  Final battlefield samples: {stats['total_final_samples']}")
    print(f"  SNR accuracy - Mean error: {stats['snr_accuracy']['mean_error']:.2f} dB")
    print(f"  SNR accuracy - Std error: {stats['snr_accuracy']['std_error']:.2f} dB")
    print(f"\\n  Noise type distribution:")
    for noise_type, count in stats["noise_type_distribution"].items():
        percentage = count / stats["total_final_samples"] * 100
        emoji = {"helicopter": "🚁", "weather": "🌧️", "weapon": "💥", "background": "👥"}.get(noise_type, "")
        print(f"    {emoji}{noise_type}: {count:,} samples ({percentage:.1f}%)")

    return metadata_final, stats

if __name__ == "__main__":
    try:
        print("="*60)
        print("🎯 ENHANCED BATTLEFIELD DATA PROCESSING")
        print("   With Improved SNR Control & Helicopter Noise")
        print("="*60)

        print("Configuration:")
        print(f"  Speakers: {ENHANCED_CONFIG['input_speech_dirs']}")
        print(f"  Speed factors: {ENHANCED_CONFIG['speed_factors']}")
        print(f"  SNR levels: {ENHANCED_CONFIG['snr_levels']}")
        print(f"  Dynamic intensity for negative SNRs: {ENHANCED_CONFIG['dynamic_intensity']}")
        print("="*60)

        result, stats = main_enhanced_processing()

        print("\\n" + "="*60)
        print("🎉 ENHANCED PROCESSING COMPLETE!")
        print("="*60)

    except Exception as e:
        print(f"\\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
'''

# Save enhanced code
with open('process_data_enhanced.py', 'w') as f:
    f.write(enhanced_processing_code)

print("✅ Created: process_data_enhanced.py")

# Create analysis script for your specific issues
analysis_code = '''
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def analyze_wer_patterns():
    """Analyze your WER results and provide data generation recommendations"""
    print("🎯 Analyzing Your WER Results for Data Generation Optimization")
    print("="*60)

    # Based on your WER results
    wer_data = {
        "SNR": [-10, -5, 0, 5, 10],
        "Your_WER": [5.56, 13.19, 10.83, 16.20, 0.00],  # From your data
        "Baseline_WER": [92.59, 107.86, 107.86, 157.50, 105.42]
    }

    df_wer = pd.DataFrame(wer_data)

    # Calculate improvement factor
    df_wer["Improvement_Factor"] = df_wer["Baseline_WER"] / df_wer["Your_WER"]
    df_wer["Improvement_Factor"] = df_wer["Improvement_Factor"].replace([np.inf, -np.inf], 100)

    print("\\n📊 Your WER Results by SNR:")
    print(df_wer.to_string())

    # Analyze patterns
    print("\\n🔍 Key Observations from Your Results:")
    print("="*60)

    # 1. Performance degradation at SNR=5dB and -5dB
    print("\\n1. Performance degradation at SNR=5dB and -5dB is significant:")
    print(f"   - SNR=5dB: WER=16.20% (worst)")
    print(f"   - SNR=-5dB: WER=13.19% (second worst)")
    print(f"   - Possible cause: Moderate SNR noise features are hardest to handle")
    print(f"   - Recommendation: Add more diverse noise combinations for these SNRs")

    # 2. Perfect recognition at SNR=10dB
    print("\\n2. Perfect recognition at SNR=10dB (0% WER):")
    print(f"   - Your model performs excellently in clean conditions")
    print(f"   - Recommendation: Reduce SNR=10dB samples, increase challenging samples")

    # 3. Helicopter noise has the greatest impact
    print("\\n3. Helicopter noise is the biggest challenge:")
    print(f"   - With helicopter noise WER: 22.92%")
    print(f"   - Without helicopter noise WER: 7.81%")
    print(f"   - Difference: 15.11% (critical improvement area)")
    print(f"   - Recommendation: Significantly increase helicopter noise diversity and intensity")

    # 4. Speed impact analysis
    print("\\n4. Speed impact analysis:")
    print(f"   - Speed 1.0: WER=10.00%, CER=2.37% (baseline)")
    print(f"   - Speed 0.9: WER=17.50%, CER=12.46% (poor)")
    print(f"   - Speed 1.1: WER=5.00%, CER=0.79% (counterintuitively better)")
    print(f"   - Finding: Model may prefer slightly faster speech")
    print(f"   - Recommendation: Add more speed variations between 0.9-1.1")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 1. SNR vs WER
    ax1 = axes[0, 0]
    ax1.plot(df_wer["SNR"], df_wer["Your_WER"], 'o-', linewidth=3, markersize=10, label='Your Model', color='blue')
    ax1.plot(df_wer["SNR"], df_wer["Baseline_WER"], 'o--', linewidth=2, markersize=8, label='Baseline', color='red', alpha=0.7)
    ax1.fill_between([-5, 5], 0, 25, alpha=0.2, color='red', label='Problem Area')
    ax1.set_xlabel('SNR (dB)', fontsize=12)
    ax1.set_ylabel('WER (%)', fontsize=12)
    ax1.set_title('WER by SNR - Your Model vs Baseline', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2. Improvement factor
    ax2 = axes[0, 1]
    bars = ax2.bar(df_wer["SNR"], df_wer["Improvement_Factor"], color=['green' if x>10 else 'orange' for x in df_wer["Improvement_Factor"]])
    ax2.axhline(y=10, color='red', linestyle='--', linewidth=2, label='10x Improvement')
    ax2.set_xlabel('SNR (dB)', fontsize=12)
    ax2.set_ylabel('Improvement Factor', fontsize=12)
    ax2.set_title('Improvement over Baseline by SNR', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.legend()

    # 3. Noise type impact
    ax3 = axes[1, 0]
    noise_types = ['Helicopter', 'No Helicopter']
    noise_wer = [22.92, 7.81]
    colors = ['red', 'green']
    bars = ax3.bar(noise_types, noise_wer, color=colors)
    ax3.set_ylabel('WER (%)', fontsize=12)
    ax3.set_title('Impact of Helicopter Noise', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    # Add value labels
    for bar, wer in zip(bars, noise_wer):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{wer:.1f}%', ha='center', va='bottom', fontweight='bold')

    # 4. Speed impact
    ax4 = axes[1, 1]
    speeds = [0.9, 1.0, 1.1]
    speed_wer = [17.50, 10.00, 5.00]
    ax4.plot(speeds, speed_wer, 'o-', linewidth=3, markersize=10, color='purple')
    ax4.set_xlabel('Speed Factor', fontsize=12)
    ax4.set_ylabel('WER (%)', fontsize=12)
    ax4.set_title('WER by Speech Speed', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    # Mark best speed
    ax4.annotate('Best Performance', xy=(1.1, 5.0), xytext=(1.05, 15),
                arrowprops=dict(arrowstyle='->', color='red', linewidth=2),
                fontsize=11, fontweight='bold')

    plt.suptitle('Battlefield ASR Performance Analysis for Data Generation Optimization',
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('wer_analysis_for_data_generation.png', dpi=120, bbox_inches='tight')
    plt.show()

    # Data generation recommendations
    print("\\n" + "="*60)
    print("💡 DATA GENERATION RECOMMENDATIONS")
    print("="*60)

    print("\\n🎯 PRIORITY 1: Improve Helicopter Noise Data")
    print("   - Helicopter noise causes 3x higher WER")
    print("   - Action: Create more diverse helicopter noises")
    print("   - Use: Real recordings + enhanced synthetic")
    print("   - Add: Doppler effects, distance variations, multiple helicopters")

    print("\\n🎯 PRIORITY 2: Optimize SNR=±5dB Samples")
    print("   - These SNR levels show performance drop")
    print("   - Action: Create special noise mixtures for SNR±5dB")
    print("   - Add: Complex noise combinations (helicopter+weather+weapons)")
    print("   - Ensure: SNR accuracy within ±1dB for these levels")

    print("\\n🎯 PRIORITY 3: Add More Speech Speed Variations")
    print("   - Model shows interesting speed preference")
    print("   - Action: Add more speed factors: [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]")
    print("   - Focus: More samples at 0.9x (problematic) and 1.1x (good)")

    print("\\n🎯 PRIORITY 4: Balance Dataset Composition")
    print("   - Current: 5 speakers × 50 recordings × total")
    print("   - Adjust: More samples for challenging conditions")
    print("   - Helicopter-heavy: 30% of dataset")
    print("   - SNR±5dB: 25% of dataset")
    print("   - Speed variations: Distribute based on WER results")

    print("\\n🎯 TECHNICAL IMPROVEMENTS:")
    print("   1. Use RMS-based SNR calculation (more accurate)")
    print("   2. Add noise type metadata for better analysis")
    print("   3. Implement dynamic noise intensity based on SNR")
    print("   4. Add spectral shaping for realistic battlefield noise")
    print("   5. Include noise overlap patterns (sequential vs simultaneous)")

    print("\\n📊 EXPECTED IMPROVEMENTS:")
    print("   - Helicopter noise WER: 22.92% → <15%")
    print("   - SNR±5dB WER: ~15% → <10%")
    print("   - Overall WER: 10.83% → <8%")

    return df_wer

def create_optimized_data_generation_plan():
    """Create optimized data generation plan"""
    print("\\n" + "="*60)
    print("📋 OPTIMIZED DATA GENERATION PLAN")
    print("="*60)

    plan = {
        "total_samples_target": 10000,  # Increase sample diversity

        "snr_distribution": {
            -10: 0.10,  # 10% - extreme challenge
            -7: 0.08,   # 8%
            -5: 0.12,   # 12% - focus area
            -3: 0.10,   # 10%
            0: 0.15,    # 15%
            3: 0.10,    # 10%
            5: 0.12,    # 12% - focus area
            7: 0.08,    # 8%
            10: 0.05    # 5% - reduce clean samples
        },

        "noise_type_distribution": {
            "helicopter_only": 0.20,     # 20% - focus area
            "helicopter+weather": 0.15,  # 15%
            "helicopter+weapon": 0.10,   # 10%
            "weather_only": 0.15,        # 15%
            "weapon_only": 0.10,         # 10%
            "background_only": 0.10,     # 10%
            "mixed": 0.15,               # 15%
            "clean": 0.05                # 5%
        },

        "speed_distribution": {
            0.85: 0.10,  # 10% - very slow
            0.90: 0.15,  # 15% - problem area
            0.95: 0.10,  # 10%
            1.00: 0.20,  # 20% - baseline
            1.05: 0.15,  # 15%
            1.10: 0.20,  # 20% - good performance area
            1.15: 0.10   # 10% - very fast
        },

        "scene_intensity_distribution": {
            "light": 0.30,   # 30%
            "medium": 0.50,  # 50%
            "heavy": 0.20    # 20%
        }
    }

    print("\\n📈 Distribution Plan:")
    print("---------------------")

    print("\\n1. SNR Distribution (based on your WER results):")
    for snr, percentage in plan["snr_distribution"].items():
        samples = int(plan["total_samples_target"] * percentage)
        print(f"   SNR {snr:3d} dB: {percentage*100:5.1f}% ({samples:5d} samples)")

    print("\\n2. Noise Type Distribution (helicopter focus):")
    for noise_type, percentage in plan["noise_type_distribution"].items():
        samples = int(plan["total_samples_target"] * percentage)
        emoji = ""
        if "helicopter" in noise_type:
            emoji = "🚁 "
        elif "weather" in noise_type:
            emoji = "🌧️ "
        elif "weapon" in noise_type:
            emoji = "💥 "
        elif "background" in noise_type:
            emoji = "👥 "

        print(f"   {emoji}{noise_type:20s}: {percentage*100:5.1f}% ({samples:5d} samples)")

    print("\\n3. Speed Distribution (address 0.9x weakness):")
    for speed, percentage in plan["speed_distribution"].items():
        samples = int(plan["total_samples_target"] * percentage)
        highlight = "← Focus" if speed == 0.9 else "← Good" if speed == 1.1 else ""
        print(f"   Speed {speed:4.2f}: {percentage*100:5.1f}% ({samples:5d} samples) {highlight}")

    print("\\n4. Scene Intensity:")
    for scene, percentage in plan["scene_intensity_distribution"].items():
        samples = int(plan["total_samples_target"] * percentage)
        print(f"   {scene:6s}: {percentage*100:5.1f}% ({samples:5d} samples)")

    # Verification check
    total_percentage = sum(plan["snr_distribution"].values())
    print(f"\\n✓ Total SNR distribution: {total_percentage*100:.1f}%")

    print("\\n🎯 Implementation in Code:")
    print("   - Update CONFIG with these distributions")
    print("   - Modify create_scene_noise() to follow noise_type_distribution")
    print("   - Add weighted sampling based on WER results")

    return plan

if __name__ == "__main__":
    # Analyze WER results
    df_results = analyze_wer_patterns()

    # Create optimization plan
    generation_plan = create_optimized_data_generation_plan()

    print("\\n" + "="*60)
    print("✅ ANALYSIS COMPLETE")
    print("="*60)
    print("\\nNext steps:")
    print("1. Run the enhanced data generator: !python process_data_enhanced.py")
    print("2. Verify SNR accuracy with new method")
    print("3. Focus on helicopter and SNR±5dB samples")
    print("4. Retrain model with optimized dataset")
    print("\\nExpected improvement: Overall WER < 8% 🎯")
'''

# Save analysis script
with open('analyze_wer_for_data_generation.py', 'w') as f:
    f.write(analysis_code)

print("✅ Created: analyze_wer_for_data_generation.py")

# Run analysis
print("\n" + "="*60)
print("📊 Analyzing your WER results for data generation optimization...")
print("="*60)


!python process_data_enhanced.py

def check_results_all_noises():
    """Check processing results for all speakers and noise types"""
    import glob
    import json

    print("\n📁 Generated directories and files:")
    print("-"*60)

    # Check main output directories
    directories = ["augmented_speech", "final_dataset"]
    total_files = 0

    # Noise type statistics
    noise_type_counts = {
        "weather": 0,
        "helicopter": 0,
        "background": 0,
        "weapon": 0,
        "radio": 0,
        "clean": 0
    }

    for dir_name in directories:
        if os.path.exists(dir_name):
            files = glob.glob(f"{dir_name}/*.wav")
            total_files += len(files)

            print(f"\n📂 {dir_name}/: {len(files):,} files")

            # Categorize by noise type (only for final_dataset)
            if dir_name == "final_dataset":
                for f in files:
                    filename = os.path.basename(f)
                    # Check noise type
                    if "weather" in filename:
                        noise_type_counts["weather"] += 1
                    if "helicopter" in filename:
                        noise_type_counts["helicopter"] += 1
                    if "background" in filename:
                        noise_type_counts["background"] += 1
                    if "weapon" in filename:
                        noise_type_counts["weapon"] += 1
                    if "radio" in filename:
                        noise_type_counts["radio"] += 1

                # Count files without special noise
                for f in files:
                    filename = os.path.basename(f)
                    has_special_noise = any(noise in filename for noise in ["weather", "helicopter", "background", "weapon", "radio"])
                    if not has_special_noise:
                        noise_type_counts["clean"] += 1

                # Display category statistics
                print(f"\n📊 Noise type breakdown:")
                for noise_type, count in noise_type_counts.items():
                    if count > 0:
                        emoji = ""
                        if noise_type == "weather": emoji = "🌧️ "
                        elif noise_type == "helicopter": emoji = "🚁 "
                        elif noise_type == "background": emoji = "👥 "
                        elif noise_type == "weapon": emoji = "💥 "
                        elif noise_type == "radio": emoji = "📻 "
                        elif noise_type == "clean": emoji = "🔇 "

                        percentage = count/len(files)*100 if len(files) > 0 else 0
                        print(f"  {emoji}{noise_type}: {count:,} samples ({percentage:.1f}%)")

                # Show sample files
                if files:
                    print(f"\n📄 Sample files (showing diversity):")
                    sample_files = files[:3] + files[-3:] if len(files) > 6 else files[:5]
                    for f in sample_files:
                        filename = os.path.basename(f)
                        emojis = []
                        if "weather" in filename: emojis.append("🌧️")
                        if "helicopter" in filename: emojis.append("🚁")
                        if "background" in filename: emojis.append("👥")
                        if "weapon" in filename: emojis.append("💥")
                        if "radio" in filename: emojis.append("📻")

                        emoji_str = " ".join(emojis) if emojis else "🔇"
                        print(f"  {emoji_str} {filename}")
        else:
            print(f"\n❌ Missing: {dir_name}/")

    print(f"\n📊 Total generated audio files: {total_files:,}")

    # Check metadata files
    print("\n📄 Metadata and statistics:")
    print("-"*60)

    metadata_files = ["metadata_speed.csv", "metadata_final.csv",
                      "processing_stats.json", "processing_results_all_noises.png"]

    for file in metadata_files:
        if os.path.exists(file):
            file_size = os.path.getsize(file)
            if file.endswith('.csv'):
                try:
                    import pandas as pd
                    df = pd.read_csv(file)
                    rows = len(df)
                    print(f"✅ {file}: {rows:,} rows, {file_size/1024:.1f} KB")

                    # Display some statistics
                    if file == "metadata_final.csv":
                        # Check noise type columns
                        noise_cols = ["has_weather", "has_helicopter", "has_background", "has_weapon", "has_radio"]
                        available_cols = [col for col in noise_cols if col in df.columns]
                        if available_cols:
                            print(f"     Noise type statistics:")
                            for col in available_cols:
                                count = df[col].sum()
                                noise_type = col.replace("has_", "")
                                emoji = ""
                                if noise_type == "weather": emoji = "🌧️"
                                elif noise_type == "helicopter": emoji = "🚁"
                                elif noise_type == "background": emoji = "👥"
                                elif noise_type == "weapon": emoji = "💥"
                                elif noise_type == "radio": emoji = "📻"

                                print(f"        {emoji}{noise_type}: {count:,}")

                        # Display speaker statistics
                        if "speaker" in df.columns:
                            speakers = df["speaker"].unique()
                            print(f"     Speakers: {list(speakers)}")

                except Exception as e:
                    print(f"✅ {file}: {file_size/1024:.1f} KB (error reading: {e})")

            elif file.endswith('.json'):
                try:
                    with open(file, 'r') as f:
                        stats = json.load(f)
                    print(f"✅ {file}: {len(stats)} stats, {file_size/1024:.1f} KB")

                    # Display key statistics
                    if "noise_type_stats" in stats:
                        print(f"     Noise type statistics:")
                        for noise_type, count in stats["noise_type_stats"].items():
                            emoji = ""
                            if noise_type == "weather": emoji = "🌧️"
                            elif noise_type == "helicopter": emoji = "🚁"
                            elif noise_type == "background": emoji = "👥"
                            elif noise_type == "weapon": emoji = "💥"
                            elif noise_type == "radio": emoji = "📻"
                            elif noise_type == "clean": emoji = "🔇"

                            print(f"        {emoji}{noise_type}: {count:,}")
                except:
                    print(f"✅ {file}: {file_size/1024:.1f} KB")

            else:
                print(f"✅ {file}: {file_size/1024:.1f} KB")
        else:
            print(f"❌ Missing: {file}")

check_results_all_noises()
