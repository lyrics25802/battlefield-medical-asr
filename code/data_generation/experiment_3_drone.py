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

# 5. Verify audio files
print("\n" + "="*60)
print("🔍 Verifying audio files (5 speakers, all noise types)...")
print("="*60)

def verify_audio_files():
    """Verify audio files (supports multiple speakers and all noise types)"""
    import librosa
    import glob

    # Check speaker directories
    speaker_dirs = ["test_rachel", "test_adam", "test_alice", "test_nina", "test_victor"]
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

    # Check battlefield noises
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
                for f in files[:2]:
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

# 6. Create data processing code
print("\n" + "="*60)
print("💾 Creating processing script for 5 speakers + all noise types...")
print("="*60)

# Clean old files
import shutil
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
import warnings
from scipy import signal
warnings.filterwarnings('ignore')

print("🎯 Starting ENHANCED data processing with improved SNR control...")

# Optimized configuration parameters
ENHANCED_CONFIG = {
    "input_speech_dirs": ["test_rachel", "test_adam", "test_alice", "test_nina", "test_victor"],
    "input_noise_dir": "battlefield_noises",
    "output_augmented_dir": "augmented_speech",
    "output_final_dir": "final_dataset",
    "sample_rate": 16000,

    # Speed configuration
    "speed_factors": [0.9, 0.95, 1.0, 1.05, 1.1],

    # Scene configuration
    "scenes": ["light", "medium", "heavy"],

    # SNR configuration
    "snr_levels": [-12, -10, -8, -7, -6, -5, -4, -3, -2, -1,
                   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],

    # Noise type probabilities
    "noise_probabilities": {
        "helicopter": 0.30,
        "drone": 0.80,
        "weather": 0.20,
        "weapon": 0.15,
        "background": 0.20,
        "radio": 0.10,

        "snr_adjustments": {
            -5: {"drone": 0.95, "helicopter": 0.50},
            -10: {"drone": 0.85, "helicopter": 0.40},
            7: {"drone": 0.70, "helicopter": 0.30}
        }
    },

    # Target number of samples
    "target_samples": 50000,

    # Dynamic intensity
    "dynamic_intensity": {
        -12: 2.0, -10: 2.0, -8: 1.8, -7: 1.8,
        -6: 1.6, -5: 1.5, -4: 1.3, -3: 1.2,
        -2: 1.1, -1: 1.0,
        0: 0.9, 1: 0.9, 2: 0.8, 3: 0.8,
        4: 0.7, 5: 0.6, 6: 0.5, 7: 0.5,
        8: 0.4, 9: 0.4, 10: 0.3
    },

    "peak_limit": 0.95
}

def calculate_snr(speech, noise):
    """Calculate actual SNR"""
    speech_power = np.mean(speech ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power < 1e-10:
        return float('inf')
    return 10 * np.log10(speech_power / noise_power)

def adjust_to_target_snr(speech, noise, target_snr_db, use_rms=False):
    """Improved SNR adjustment function"""
    # Ensure consistent length
    min_len = min(len(speech), len(noise))
    if min_len == 0:
        return np.zeros_like(speech)

    speech = speech[:min_len]
    noise = noise[:min_len]

    # Calculate speech power
    if use_rms:
        speech_power = np.sqrt(np.mean(speech ** 2))
        if speech_power < 1e-10:
            return noise

        target_noise_rms = speech_power / (10 ** (target_snr_db / 20.0))
        current_noise_rms = np.sqrt(np.mean(noise ** 2))

        if current_noise_rms < 1e-10:
            noise = np.random.randn(min_len) * target_noise_rms
        else:
            gain = target_noise_rms / current_noise_rms
            noise = noise * gain
    else:
        speech_power = np.mean(speech ** 2)
        if speech_power < 1e-10:
            return noise

        target_snr_linear = 10 ** (target_snr_db / 10.0)
        noise_power = np.mean(noise ** 2)

        if noise_power > 0:
            target_noise_power = speech_power / target_snr_linear
            gain = np.sqrt(target_noise_power / noise_power)
            noise = noise * gain
        else:
            target_noise_power = speech_power / target_snr_linear
            noise = np.random.randn(min_len) * np.sqrt(target_noise_power)

    return noise

def load_and_categorize_noise(noise_dir, sample_rate):
    """Load and categorize noise files"""
    noises = {}

    if not os.path.exists(noise_dir):
        print(f"⚠️  Noise directory not found: {noise_dir}")
        return noises

    categories = {
        "helicopter": ["helicopter", "chopper", "rotor", "helo", "apache", "blackhawk"],
        "drone": ["drone", "uav", "quadcopter", "hexacopter", "mavic", "phantom", "inspire"],
        "weather": ["rain", "wind", "storm", "weather", "thunder", "heavyrain", "strongwind"],
        "weapon": ["gunfire", "explosion", "gun", "shot", "rifle", "artillery", "mortar"],
        "background": ["crowd", "background", "people", "voices", "commotion", "talking", "shouting"],
        "radio": ["radio", "static", "comm", "walkie", "transmission", "interference"],
        "vehicle": ["engine", "vehicle", "tank", "truck", "armor"],
        "misc": ["ambient", "environment", "battle", "warzone"]
    }

    # Traverse all subdirectories and files
    for root, dirs, files in os.walk(noise_dir):
        for filename in files:
            if filename.endswith('.wav'):
                filepath = os.path.join(root, filename)
                try:
                    noise, sr = librosa.load(filepath, sr=sample_rate)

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
                        "path": filepath,
                        "data": noise,
                        "duration": len(noise)/sr,
                        "rms": np.sqrt(np.mean(noise ** 2))
                    })

                except Exception as e:
                    print(f"⚠️  Failed to load {filename}: {e}")

    # Print loading statistics
    print(f"\\n📊 Loaded noise categories:")
    for cat, items in noises.items():
        emoji = {"helicopter": "🚁", "drone": "🛸", "weather": "🌧️",
                "weapon": "💥", "background": "👥", "radio": "📻"}.get(cat, "📁")
        print(f"  {emoji} {cat}: {len(items)} files")

        for item in items[:3]:
            print(f"     - {item['name']} ({item['duration']:.1f}s)")

    return noises

def select_noises_for_snr(target_snr, loaded_noises):
    """Select noise types based on SNR"""
    selected = []
    probs = ENHANCED_CONFIG["noise_probabilities"].copy()

    # Apply SNR-specific adjustments
    if target_snr in probs.get("snr_adjustments", {}):
        for noise_type, prob in probs["snr_adjustments"][target_snr].items():
            probs[noise_type] = prob

    # Randomly select each noise type
    for noise_type, prob in probs.items():
        if noise_type == "snr_adjustments":
            continue
        if noise_type in loaded_noises and len(loaded_noises[noise_type]) > 0:
            if np.random.random() < prob:
                selected.append(noise_type)

    return selected

def create_scene_noise(duration_seconds, scene_type, target_snr, sample_rate, loaded_noises):
    """Create scene noise"""
    samples = int(duration_seconds * sample_rate)

    # Scene base intensity
    if scene_type == "light":
        base_level = 0.3
    elif scene_type == "medium":
        base_level = 0.6
    else:  # heavy
        base_level = 1.0

    # Dynamic intensity adjustment
    intensity_factor = ENHANCED_CONFIG["dynamic_intensity"].get(target_snr, 1.0)
    base_level *= intensity_factor

    # Select noise types
    selected_noise_types = select_noises_for_snr(target_snr, loaded_noises)

    # Initialize noise
    total_noise = np.zeros(samples)

    # Add real noise for each selected noise type
    for noise_type in selected_noise_types:
        if noise_type in loaded_noises and len(loaded_noises[noise_type]) > 0:
            # Randomly select a noise file
            noise_item = np.random.choice(loaded_noises[noise_type])
            noise_data = noise_item["data"].copy()

            # Randomly crop a segment (match length)
            if len(noise_data) > samples:
                start = np.random.randint(0, len(noise_data) - samples)
                noise_data = noise_data[start:start+samples]
            elif len(noise_data) < samples:
                # Loop playback
                repeats = int(np.ceil(samples / len(noise_data)))
                noise_data = np.tile(noise_data, repeats)[:samples]

            # Random gain
            gain = base_level * (0.5 + 0.5 * np.random.random())
            total_noise += noise_data * gain

    # Add base ambient noise
    if len(selected_noise_types) == 0 or np.max(np.abs(total_noise)) < 0.01:
        ambient = np.random.randn(samples) * 0.1 * base_level
        total_noise += ambient

        # Low frequency rumble
        t = np.linspace(0, duration_seconds, samples)
        rumble = np.sin(2 * np.pi * 45 * t)
        rumble += 0.3 * np.sin(2 * np.pi * 90 * t)
        total_noise += rumble * 0.3 * base_level

    return total_noise, selected_noise_types

def main_enhanced_processing():
    """Main processing function"""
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

    # 5. Generate final samples
    print(f"\\n5. Generating {ENHANCED_CONFIG['target_samples']:,} final samples...")

    metadata_final = []
    snr_accuracy_data = []

    # Create SNR distribution - fixed probability sum issue
    snr_weights = {
        -12: 0.03, -10: 0.08, -8: 0.04, -7: 0.05,
        -6: 0.06, -5: 0.20, -4: 0.06, -3: 0.05,
        -2: 0.03, -1: 0.02,
        0: 0.02, 1: 0.02, 2: 0.02, 3: 0.02,
        4: 0.02, 5: 0.02, 6: 0.03, 7: 0.08,
        8: 0.03, 9: 0.02, 10: 0.02
    }

    # Normalize probabilities
    total_weight = sum(snr_weights.values())
    snr_values = list(snr_weights.keys())
    snr_probs = [w / total_weight for w in snr_weights.values()]

    print(f"Normalized probability sum: {sum(snr_probs)}")  # Debug info

    pbar = tqdm(total=ENHANCED_CONFIG['target_samples'], desc="Generating samples")

    while len(metadata_final) < ENHANCED_CONFIG['target_samples']:
        try:
            speed_item = np.random.choice(metadata_speed)

            # Load audio
            audio_path = os.path.join(ENHANCED_CONFIG["output_augmented_dir"], speed_item["augmented_file"])
            speech_audio, sr = librosa.load(audio_path, sr=ENHANCED_CONFIG["sample_rate"])
            duration = len(speech_audio) / sr

            # Randomly select scene
            scene = np.random.choice(ENHANCED_CONFIG["scenes"])

            # Randomly select SNR based on weights
            target_snr = np.random.choice(snr_values, p=snr_probs)

            # Create scene noise
            scene_noise, noise_types = create_scene_noise(
                duration, scene, target_snr, sr, loaded_noises
            )

            # Ensure consistent length
            min_len = min(len(speech_audio), len(scene_noise))
            speech = speech_audio[:min_len]
            noise = scene_noise[:min_len]

            # Adjust SNR
            adjusted_noise = adjust_to_target_snr(speech, noise, target_snr, use_rms=True)

            # Mix
            mixed = speech + adjusted_noise

            # Calculate actual SNR
            actual_snr = calculate_snr(speech, adjusted_noise)

            # Prevent clipping
            peak = np.max(np.abs(mixed))
            if peak > ENHANCED_CONFIG["peak_limit"]:
                mixed = mixed * ENHANCED_CONFIG["peak_limit"] / peak

            # Generate filename
            noise_tag = "_".join(noise_types[:3]) if noise_types else "clean"
            output_name = f"sample_{len(metadata_final):06d}_snr{target_snr}_sp{speed_item['speed_factor']:.2f}_{scene}_{noise_tag}.wav"
            output_path = os.path.join(ENHANCED_CONFIG["output_final_dir"], output_name)
            sf.write(output_path, mixed, sr)

            # Record metadata
            metadata_final.append({
                "file": output_name,
                "speech_num": speed_item["file_num"],
                "speaker": speed_item["speaker_id"],
                "speed_factor": speed_item["speed_factor"],
                "scene": scene,
                "target_snr": target_snr,
                "actual_snr": round(actual_snr, 2),
                "snr_error": round(actual_snr - target_snr, 2),
                "duration": len(mixed)/sr,
                "peak": round(np.max(np.abs(mixed)), 4),
                "has_drone": "drone" in noise_types,
                "has_helicopter": "helicopter" in noise_types,
                "has_weather": "weather" in noise_types,
                "has_weapon": "weapon" in noise_types,
                "has_background": "background" in noise_types,
                "has_radio": "radio" in noise_types,
                "noise_types": ",".join(noise_types)
            })

            # Record SNR accuracy
            snr_accuracy_data.append({
                "target_snr": target_snr,
                "actual_snr": actual_snr,
                "error": actual_snr - target_snr,
                "scene": scene,
                "speed": speed_item["speed_factor"]
            })

            pbar.update(1)

        except Exception as e:
            print(f"⚠️  Error: {e}")
            continue

    pbar.close()

    print(f"\\n✅ Created {len(metadata_final)} final battlefield samples")

    # 6. SNR accuracy analysis
    print("\\n📊 Enhanced SNR Accuracy Report:")
    print("-"*60)

    df_snr = pd.DataFrame(snr_accuracy_data)

    if len(df_snr) > 0:
        for target_snr in sorted(ENHANCED_CONFIG["snr_levels"]):
            subset = df_snr[df_snr["target_snr"] == target_snr]
            if len(subset) > 0:
                avg_actual = subset["actual_snr"].mean()
                std_actual = subset["actual_snr"].std()
                avg_error = subset["error"].mean()
                std_error = subset["error"].std()

                error_magnitude = abs(avg_error)
                if error_magnitude < 1.0:
                    status = "✅ Excellent"
                elif error_magnitude < 2.0:
                    status = "⚠️  Good"
                elif error_magnitude < 3.0:
                    status = "⚠️  Acceptable"
                else:
                    status = "❌ Needs improvement"

                print(f"  Target SNR {target_snr:3d} dB:")
                print(f"    Actual: {avg_actual:6.1f} ± {std_actual:.1f} dB")
                print(f"    Error:  {avg_error:6.1f} ± {std_error:.1f} dB")
                print(f"    Status: {status}")
                print()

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
            "drone": sum(m["has_drone"] for m in metadata_final),
            "weather": sum(m["has_weather"] for m in metadata_final),
            "weapon": sum(m["has_weapon"] for m in metadata_final),
            "background": sum(m["has_background"] for m in metadata_final),
            "radio": sum(m["has_radio"] for m in metadata_final)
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
        percentage = count / stats["total_final_samples"] * 100 if stats["total_final_samples"] > 0 else 0
        emoji = {"helicopter": "🚁", "drone": "🛸", "weather": "🌧️",
                "weapon": "💥", "background": "👥", "radio": "📻"}.get(noise_type, "")
        print(f"    {emoji}{noise_type}: {count:,} samples ({percentage:.1f}%)")

    return metadata_final, stats

if __name__ == "__main__":
    try:
        print("="*60)
        print("🎯 ENHANCED BATTLEFIELD DATA PROCESSING")
        print("   With Improved SNR Control")
        print("="*60)

        print("Configuration:")
        print(f"  Speakers: {ENHANCED_CONFIG['input_speech_dirs']}")
        print(f"  Speed factors: {ENHANCED_CONFIG['speed_factors']}")
        print(f"  SNR levels: {ENHANCED_CONFIG['snr_levels']}")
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

# Run processing script
!python process_data_enhanced.py

def check_results_all_noises():
    """Check generated results"""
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
        "drone": 0,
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
                    if "weather" in filename:
                        noise_type_counts["weather"] += 1
                    if "helicopter" in filename:
                        noise_type_counts["helicopter"] += 1
                    if "drone" in filename:
                        noise_type_counts["drone"] += 1
                    if "background" in filename:
                        noise_type_counts["background"] += 1
                    if "weapon" in filename:
                        noise_type_counts["weapon"] += 1
                    if "radio" in filename:
                        noise_type_counts["radio"] += 1

                # Count files without special noise
                for f in files:
                    filename = os.path.basename(f)
                    has_special_noise = any(noise in filename for noise in ["weather", "helicopter", "drone", "background", "weapon", "radio"])
                    if not has_special_noise:
                        noise_type_counts["clean"] += 1

                # Display category statistics
                print(f"\n📊 Noise type breakdown:")
                for noise_type, count in noise_type_counts.items():
                    if count > 0:
                        emoji = ""
                        if noise_type == "weather": emoji = "🌧️ "
                        elif noise_type == "helicopter": emoji = "🚁 "
                        elif noise_type == "drone": emoji = "🛸 "
                        elif noise_type == "background": emoji = "👥 "
                        elif noise_type == "weapon": emoji = "💥 "
                        elif noise_type == "radio": emoji = "📻 "
                        elif noise_type == "clean": emoji = "🔇 "

                        percentage = count/len(files)*100 if len(files) > 0 else 0
                        print(f"  {emoji}{noise_type}: {count:,} samples ({percentage:.1f}%)")

                # Show sample files
                if files:
                    print(f"\n📄 Sample files:")
                    sample_files = files[:3] + files[-3:] if len(files) > 6 else files[:5]
                    for f in sample_files:
                        filename = os.path.basename(f)
                        emojis = []
                        if "weather" in filename: emojis.append("🌧️")
                        if "helicopter" in filename: emojis.append("🚁")
                        if "drone" in filename: emojis.append("🛸")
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

    metadata_files = ["metadata_speed_enhanced.csv", "metadata_final_enhanced.csv",
                      "processing_stats_enhanced.json"]

    for file in metadata_files:
        if os.path.exists(file):
            file_size = os.path.getsize(file)
            if file.endswith('.csv'):
                try:
                    df = pd.read_csv(file)
                    rows = len(df)
                    print(f"✅ {file}: {rows:,} rows, {file_size/1024:.1f} KB")
                except Exception as e:
                    print(f"✅ {file}: {file_size/1024:.1f} KB (error reading: {e})")
            elif file.endswith('.json'):
                try:
                    with open(file, 'r') as f:
                        stats = json.load(f)
                    print(f"✅ {file}: {len(stats)} stats, {file_size/1024:.1f} KB")

                    # Display key statistics
                    if "noise_type_distribution" in stats:
                        print(f"     Noise type statistics:")
                        for noise_type, count in stats["noise_type_distribution"].items():
                            emoji = ""
                            if noise_type == "weather": emoji = "🌧️"
                            elif noise_type == "helicopter": emoji = "🚁"
                            elif noise_type == "drone": emoji = "🛸"
                            elif noise_type == "background": emoji = "👥"
                            elif noise_type == "weapon": emoji = "💥"
                            elif noise_type == "radio": emoji = "📻"
                            print(f"        {emoji}{noise_type}: {count:,}")
                except:
                    print(f"✅ {file}: {file_size/1024:.1f} KB")
        else:
            print(f"❌ Missing: {file}")

check_results_all_noises()
