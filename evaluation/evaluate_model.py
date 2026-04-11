import numpy as np
import librosa
import os
import warnings
import re
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import pandas as pd
from jiwer import wer, cer
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import random
from collections import defaultdict

warnings.filterwarnings('ignore')

print("="*70)
print("🎯 Battlefield Medical Speech Recognition Model Performance Evaluation (Optimized for Training Results)")
print("="*70)

# ===================== Configuration =====================
CONFIG = {
    "model_paths": {
        "trained": "/content/drive/MyDrive/battlefield_project/battlefield_medical_o7/checkpoint-1000",
        "baseline": "openai/whisper-small",
        "whisper_tiny": "openai/whisper-tiny",
    },
    "dataset_dir": "/content/drive/MyDrive/battlefield_project/final_dataset",
    "output_dir": "/content/drive/MyDrive/battlefield_project/evaluation_results_o7",
    "metadata_path": "/content/drive/MyDrive/battlefield_project/metadata_final_enhanced.csv",
    "sample_rate": 16000,
    "max_test_samples": 200,
    "seed": 42,

    # Your noise configuration
    "noise_config": {
        "speed_factors": [0.9, 0.95, 1.0, 1.05, 1.1],
        "scenes": ["light", "medium", "heavy"],
        "snr_levels": [-12, -10, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "noise_types": ["drone", "helicopter", "weather", "weapon", "background", "radio"],
    }
}

# Set random seed
random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])

# ===================== Medical Command Mapping =====================
MEDICAL_COMMANDS = {
    1: "Urgence absolue! Blessé critique",
    2: "Alerte rouge! Multiples blessés",
    3: "Médecin requis immédiatement",
    4: "Situation catastrophique, envoyez des renforts",
    5: "Victime inconsciente, pouls faible",
    6: "Besoin urgent de morphine 10mg",
    7: "Envoie des compresses stériles",
    8: "Requête: 2 unités de sang O négatif",
    9: "Apporte un défibrillateur rapidement",
    10: "Nécessite kit de trachéotomie d'urgence",
    11: "Hémorragie interne suspectée",
    12: "Fracture du crâne avec écoulement cérébral",
    13: "Allergie sévère, œdème de Quinque",
    14: "Injectez 0.5mg d'épinéphrine maintenant!",
    15: "Brûlure chimique oculaire grade 4",
    16: "Amputation traumatique au niveau du bras",
    17: "Choc anaphylactique en progression",
    18: "Patient intubé mais désaturant rapidement",
    19: "Accident de décompression grade III",
    20: "Besoin de kit de cricothyroïdotomie",
    21: "Embolie gazeuse confirmée",
    22: "Multiples éclats d'obus dans l'abdomen",
    23: "Brûlure par explosif 60% BSA",
    24: "Syndrome d'écrasement membre inférieur",
    25: "Injectez 100mg de succinylcholine",
    26: "Traumatisme rachidien C5-C6",
    27: "Drone médical requis en coordonnées Delta-4",
    28: "Evacuation aérienne priorité absolue",
    29: "Urgence pédiatrique: 3 ans en détresse",
    30: "Suspicion de peste pneumonique",
    31: "Évacuation immédiate ! Menace d'effondrement structural",
    32: "Arrêt cardiaque sous tir ennemi – Réanimation impossible sur zone",
    33: "Brûlure thermonucléaire avec contamination radioactive suspectée",
    34: "Nécessite un kit de thoracotomie d'urgence en zone blindée",
    35: "Syndrome de blast pulmonaire – SpO2 à 70% malgré O₂ à 15L",
    36: "Trauma facial massif – obstruction des voies aériennes imminente",
    37: "Demande de drone médical avec kit de transfusion automatisée",
    38: "Hémorragie de l'artère fémorale – garrot tactique insuffisant",
    39: "Brûlure par phosphore blanc – irrigation aqueuse urgente",
    40: "Accouchement traumatique sous feu – hémorragie post-partum",
    41: "Toxidrome neurotoxique – besoin d'atropine et de pralidoxime",
    42: "Hypothermie profonde – température centrale 28°C",
    43: "Pénurie d'antidotes chimiques – nécessite livraison par parachute",
    44: "Brèche thoracique ouverte – valve de Heimlich manquante",
    45: "Trauma pelvien instable – besoin de ceinture de stabilisation",
    46: "Cécité soudaine par flash d'explosion – pas de lésion visible",
    47: "Épidémie de choléra suspectée parmi les réfugiés",
    48: "Blessure par drone – multiples perforations profondes",
    49: "Crise d'épilepsie de status en environnement contaminé",
    50: "Urgence psychiatrique aiguë – soldat en état de stupeur catatonique",
}

# ===================== Filename Parsing =====================
def parse_filename_smart(filename):
    """Parse filename - based on your actual format"""
    info = {
        'file': filename,
        'phrase_num': 1,
        'speaker': 'unknown',
        'speed_factor': 1.0,
        'scene': 'unknown',
        'noise_types': [],
        'snr': 0,
        'valid': False
    }

    try:
        name_without_ext = filename.replace('.wav', '')
        parts = name_without_ext.split('_')

        if len(parts) >= 6 and parts[0] == 'sample':
            # Find SNR
            for part in parts:
                if part.startswith('snr'):
                    snr_str = part.replace('snr', '')
                    info['snr'] = int(snr_str)
                    break

            # Find speed factor
            for part in parts:
                if part.startswith('sp'):
                    info['speed_factor'] = float(part.replace('sp', ''))
                    break

            # Find scene
            for part in parts:
                if part in ['light', 'medium', 'heavy']:
                    info['scene'] = part
                    break

            # Find noise types
            noise_keywords = {
                'drone': ['drone'],
                'helicopter': ['helicopter', 'heli'],
                'weather': ['weather'],
                'background': ['background'],
                'weapon': ['weapon'],
                'radio': ['radio'],
                'clean': ['clean']
            }

            for part in parts:
                for noise_type, keywords in noise_keywords.items():
                    if any(keyword in part.lower() for keyword in keywords):
                        if noise_type not in info['noise_types']:
                            info['noise_types'].append(noise_type)

            info['valid'] = True

    except Exception as e:
        print(f"Failed to parse filename {filename}: {e}")

    return info

# ===================== Prepare Test Data =====================
def prepare_balanced_test_data():
    """Prepare balanced test dataset"""
    print("\n📊 Preparing balanced test data...")

    if os.path.exists(CONFIG["metadata_path"]):
        print(f"✅ Using metadata: {CONFIG['metadata_path']}")
        df = pd.read_csv(CONFIG["metadata_path"])

        if len(df) > CONFIG["max_test_samples"]:
            test_df = df.sample(CONFIG["max_test_samples"], random_state=CONFIG["seed"])
        else:
            test_df = df

        test_samples = []

        # Distribution statistics
        snr_dist = defaultdict(int)
        noise_dist = defaultdict(int)
        scene_dist = defaultdict(int)

        for _, row in test_df.iterrows():
            file_name = row['file']
            file_path = os.path.join(CONFIG["dataset_dir"], file_name)

            if not os.path.exists(file_path):
                continue

            phrase_num = int(row['speech_num'])
            expected_text = MEDICAL_COMMANDS.get(phrase_num, f"Instruction {phrase_num}")

            info = parse_filename_smart(file_name)

            # Update statistics
            snr_dist[info['snr']] += 1
            scene_dist[info['scene']] += 1
            for noise in info['noise_types']:
                noise_dist[noise] += 1

            sample = {
                "file": file_path,
                "expected": expected_text,
                "snr": info['snr'],
                "scene": info['scene'],
                "speed_factor": info['speed_factor'],
                "speaker": row.get('speaker', 'unknown'),
                "phrase_num": phrase_num,
                "noise_types": info['noise_types'],
                "has_drone": 'drone' in info['noise_types'],
                "has_helicopter": 'helicopter' in info['noise_types'],
                "has_weather": 'weather' in info['noise_types'],
                "has_weapon": 'weapon' in info['noise_types'],
                "has_background": 'background' in info['noise_types'],
                "has_radio": 'radio' in info['noise_types'],
                "noise_count": len(info['noise_types']),
            }

            test_samples.append(sample)

        # Display test data distribution
        print(f"\n📊 Test data distribution:")
        print(f"  SNR distribution: {dict(sorted(snr_dist.items()))}")
        print(f"  Scene distribution: {dict(scene_dist)}")
        print(f"  Noise distribution: {dict(noise_dist)}")
        print(f"✅ Prepared {len(test_samples)} test samples")

        return test_samples

    else:
        print(f"❌ Metadata does not exist: {CONFIG['metadata_path']}")
        return []

# ===================== Model Loading =====================
def load_models_with_fallback():
    """Load models"""
    print("\n🤖 Loading models...")

    models = {}
    model_configs = [
        ("whisper_tiny", CONFIG["model_paths"]["whisper_tiny"], "Whisper Tiny (Baseline)"),
        ("baseline", CONFIG["model_paths"]["baseline"], "Whisper Small (Baseline)"),
    ]

    # Load trained model
    trained_path = CONFIG["model_paths"]["trained"]
    if os.path.exists(trained_path):
        try:
            print(f"\n⏳ Loading trained model ({trained_path})...")
            model = WhisperForConditionalGeneration.from_pretrained(trained_path)
            processor = WhisperProcessor.from_pretrained(trained_path)

            try:
                forced_decoder_ids = processor.get_decoder_prompt_ids(
                    language="french",
                    task="transcribe"
                )
                model.config.forced_decoder_ids = forced_decoder_ids
                print("  ✅ French decoder set")
            except:
                print("  ⚠️ Using default language settings")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            model.eval()

            models["trained"] = {
                "model": model,
                "processor": processor,
                "name": "Battlefield Medical Model (Trained)",
                "device": device
            }

            print(f"  ✅ Trained model loaded successfully")

        except Exception as e:
            print(f"❌ Failed to load trained model: {e}")
    else:
        print(f"⚠️ Trained model path does not exist: {trained_path}")

    # Load other models
    for model_key, model_path, model_name in model_configs:
        try:
            print(f"\n⏳ Loading {model_name}...")

            model = WhisperForConditionalGeneration.from_pretrained(model_path)
            processor = WhisperProcessor.from_pretrained(model_path)

            try:
                forced_decoder_ids = processor.get_decoder_prompt_ids(
                    language="french",
                    task="transcribe"
                )
                model.config.forced_decoder_ids = forced_decoder_ids
                print("  ✅ French decoder set")
            except:
                print("  ⚠️ Using default language settings")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(device)
            model.eval()

            models[model_key] = {
                "model": model,
                "processor": processor,
                "name": model_name,
                "device": device
            }

            print(f"  ✅ {model_name} loaded successfully")

        except Exception as e:
            print(f"❌ Failed to load {model_name}: {e}")

    if not models:
        print("❌ No models loaded successfully")
        return None

    print(f"\n✅ Successfully loaded {len(models)} models")
    return models

# ===================== Audio Processing =====================
def process_audio_for_transcription(audio_path, target_sr=16000):
    """Process audio"""
    try:
        audio, sr = librosa.load(audio_path, sr=target_sr)
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.9
        return audio, sr
    except Exception as e:
        print(f"Audio processing failed {audio_path}: {e}")
        return None, None

# ===================== Transcription =====================
def transcribe_with_model(model_info, audio_path):
    """Transcription function"""
    try:
        model = model_info["model"]
        processor = model_info["processor"]
        device = model_info["device"]

        audio, sr = process_audio_for_transcription(audio_path)
        if audio is None:
            return "Audio loading failed"

        inputs = processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt"
        )

        input_features = inputs.input_features.to(device)

        with torch.no_grad():
            try:
                predicted_ids = model.generate(
                    input_features,
                    max_length=128,
                    num_beams=3,
                    temperature=0.2,
                    language="fr",
                    task="transcribe",
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3
                )
            except:
                predicted_ids = model.generate(
                    input_features,
                    max_length=128,
                    num_beams=2
                )

        transcription = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0].strip()

        return transcription

    except Exception as e:
        print(f"Transcription failed {audio_path}: {e}")
        return "Transcription error"

# ===================== Evaluation Metrics =====================
def calculate_medical_metrics(reference, hypothesis):
    """Calculate medical command evaluation metrics"""
    reference = reference.strip().lower()
    hypothesis = hypothesis.strip().lower()

    if not reference or not hypothesis:
        return {
            "wer": 1.0,
            "cer": 1.0,
            "exact_match": 0.0,
            "keyword_score": 0.0,
            "medical_term_match": 0.0
        }

    wer_score = min(wer(reference, hypothesis), 2.0)
    cer_score = min(cer(reference, hypothesis), 2.0)
    exact_match = 1.0 if reference == hypothesis else 0.0

    medical_keywords = [
        "urgence", "alerte", "critique", "blessé", "victime",
        "médecin", "morphine", "sang", "défibrillateur", "kit",
        "traumatisme", "fracture", "hémorragie", "inconscient",
        "injectez", "brûlure", "amputation", "choc", "cardiaque"
    ]

    found_keywords = 0
    total_keywords_in_ref = 0

    for keyword in medical_keywords:
        if keyword in reference:
            total_keywords_in_ref += 1
            if keyword in hypothesis:
                found_keywords += 1

    keyword_score = found_keywords / total_keywords_in_ref if total_keywords_in_ref > 0 else 0

    medical_terms = re.findall(r'[A-Za-zÀ-ÿ\-\']+', reference)
    hypothesis_terms = re.findall(r'[A-Za-zÀ-ÿ\-\']+', hypothesis)

    if medical_terms:
        common_terms = set(medical_terms) & set(hypothesis_terms)
        term_match = len(common_terms) / len(set(medical_terms))
    else:
        term_match = 0

    return {
        "wer": wer_score,
        "cer": cer_score,
        "exact_match": exact_match,
        "keyword_score": keyword_score,
        "medical_term_match": term_match
    }

# ===================== Detailed Analysis Function =====================
def print_detailed_analysis(df):
    """Print detailed analysis results"""
    print("\n" + "="*70)
    print("📊 Detailed Performance Analysis")
    print("="*70)

    for model_name in df['model_name'].unique():
        model_df = df[df['model_name'] == model_name]

        print(f"\n{'='*60}")
        print(f"🔍 Model: {model_name}")
        print(f"{'='*60}")

        # 1. Overall performance
        print(f"\n📈 Overall performance:")
        print(f"  WER: {model_df['wer'].mean():.2%}")
        print(f"  CER: {model_df['cer'].mean():.2%}")
        print(f"  Exact match rate: {model_df['exact_match'].mean():.2%}")
        print(f"  Keyword match rate: {model_df['keyword_score'].mean():.2%}")

        # 2. SNR level analysis
        print(f"\n📊 SNR level analysis:")
        print(f"  {'SNR (dB)':>8} | {'Samples':>6} | {'WER':>8} | {'Exact Match':>8} | {'Keyword':>8}")
        print(f"  {'-'*50}")

        snr_perf = model_df.groupby('snr').agg({
            'wer': ['mean', 'count'],
            'exact_match': 'mean',
            'keyword_score': 'mean'
        }).round(4)

        for snr in sorted(model_df['snr'].unique()):
            if snr in snr_perf.index:
                count = snr_perf.loc[snr, ('wer', 'count')]
                wer_val = snr_perf.loc[snr, ('wer', 'mean')]
                exact_val = snr_perf.loc[snr, ('exact_match', 'mean')]
                keyword_val = snr_perf.loc[snr, ('keyword_score', 'mean')]

                # Performance rating
                if wer_val < 0.2:
                    grade = "⭐"  # Excellent
                elif wer_val < 0.4:
                    grade = "✓"   # Good
                elif wer_val < 0.6:
                    grade = "⚠️"  # Fair
                else:
                    grade = "❌"   # Poor

                print(f"  {grade} {snr:>6}dB | {count:>6} | {wer_val:>7.2%} | {exact_val:>7.2%} | {keyword_val:>7.2%}")

        # 3. Scene analysis
        print(f"\n🏞️ Scene analysis:")
        print(f"  {'Scene':>8} | {'Samples':>6} | {'WER':>8} | {'Exact Match':>8}")
        print(f"  {'-'*40}")

        scene_perf = model_df.groupby('scene').agg({
            'wer': ['mean', 'count'],
            'exact_match': 'mean'
        }).round(4)

        for scene in ['light', 'medium', 'heavy']:
            if scene in scene_perf.index:
                count = scene_perf.loc[scene, ('wer', 'count')]
                wer_val = scene_perf.loc[scene, ('wer', 'mean')]
                exact_val = scene_perf.loc[scene, ('exact_match', 'mean')]
                print(f"  {scene:>8} | {count:>6} | {wer_val:>7.2%} | {exact_val:>7.2%}")

        # 4. Noise type analysis
        print(f"\n🔊 Noise type impact:")
        print(f"  {'Noise Type':>12} | {'Samples':>6} | {'WER':>8} | {'W/O Noise WER':>12} | {'Diff':>8}")
        print(f"  {'-'*55}")

        noise_types = ['drone', 'helicopter', 'weather', 'weapon', 'background', 'radio']

        for noise in noise_types:
            col = f'has_{noise}'
            if col in model_df.columns:
                with_noise = model_df[model_df[col] == True]
                without_noise = model_df[model_df[col] == False]

                if len(with_noise) > 0 and len(without_noise) > 0:
                    wer_with = with_noise['wer'].mean()
                    wer_without = without_noise['wer'].mean()
                    diff = wer_with - wer_without

                    # Impact rating
                    if diff < -0.1:
                        impact = "✨ Better"
                    elif diff < 0:
                        impact = "✓ Slightly better"
                    elif diff < 0.1:
                        impact = "⚠️ Slightly worse"
                    elif diff < 0.2:
                        impact = "❌ Worse"
                    else:
                        impact = "💥 Much worse"

                    print(f"  {noise:>12} | {len(with_noise):>6} | {wer_with:>7.2%} | {wer_without:>11.2%} | {diff:>+7.2%} {impact}")

        # 5. Noise count impact
        print(f"\n🔢 Noise count impact:")
        print(f"  {'Count':>6} | {'Samples':>6} | {'WER':>8} | {'Exact Match':>8}")
        print(f"  {'-'*40}")

        noise_count_perf = model_df.groupby('noise_count').agg({
            'wer': ['mean', 'count'],
            'exact_match': 'mean'
        }).round(4)

        for count in sorted(model_df['noise_count'].unique()):
            if count in noise_count_perf.index:
                cnt = noise_count_perf.loc[count, ('wer', 'count')]
                wer_val = noise_count_perf.loc[count, ('wer', 'mean')]
                exact_val = noise_count_perf.loc[count, ('exact_match', 'mean')]
                print(f"  {count:>6} | {cnt:>6} | {wer_val:>7.2%} | {exact_val:>7.2%}")

        # 6. Speed impact
        print(f"\n⚡ Speed impact:")
        print(f"  {'Speed':>6} | {'Samples':>6} | {'WER':>8} | {'Exact Match':>8}")
        print(f"  {'-'*40}")

        speed_perf = model_df.groupby('speed_factor').agg({
            'wer': ['mean', 'count'],
            'exact_match': 'mean'
        }).round(4)

        for speed in sorted(model_df['speed_factor'].unique()):
            if speed in speed_perf.index:
                cnt = speed_perf.loc[speed, ('wer', 'count')]
                wer_val = speed_perf.loc[speed, ('wer', 'mean')]
                exact_val = speed_perf.loc[speed, ('exact_match', 'mean')]
                print(f"  {speed:>5.2f} | {cnt:>6} | {wer_val:>7.2%} | {exact_val:>7.2%}")

        # 7. Speaker impact (if available)
        if 'speaker' in model_df.columns:
            print(f"\n🗣️ Speaker impact:")
            print(f"  {'Speaker':>8} | {'Samples':>6} | {'WER':>8} | {'Exact Match':>8}")
            print(f"  {'-'*40}")

            speaker_perf = model_df.groupby('speaker').agg({
                'wer': ['mean', 'count'],
                'exact_match': 'mean'
            }).round(4)

            for speaker in model_df['speaker'].unique():
                if speaker in speaker_perf.index:
                    cnt = speaker_perf.loc[speaker, ('wer', 'count')]
                    wer_val = speaker_perf.loc[speaker, ('wer', 'mean')]
                    exact_val = speaker_perf.loc[speaker, ('exact_match', 'mean')]
                    print(f"  {speaker:>8} | {cnt:>6} | {wer_val:>7.2%} | {exact_val:>7.2%}")

        # 8. Best and worst SNR
        print(f"\n🏆 Best/Worst Performance:")

        # Best SNR
        best_snr = snr_perf.loc[snr_perf[('wer', 'mean')].idxmin()]
        best_snr_val = snr_perf[('wer', 'mean')].idxmin()
        print(f"  Best SNR: {best_snr_val}dB (WER={best_snr[('wer', 'mean')]:.2%}, n={best_snr[('wer', 'count')]})")

        # Worst SNR
        worst_snr = snr_perf.loc[snr_perf[('wer', 'mean')].idxmax()]
        worst_snr_val = snr_perf[('wer', 'mean')].idxmax()
        print(f"  Worst SNR: {worst_snr_val}dB (WER={worst_snr[('wer', 'mean')]:.2%}, n={worst_snr[('wer', 'count')]})")

        # 9. Noise impact ranking
        print(f"\n📊 Noise impact ranking:")
        noise_impacts = []
        for noise in noise_types:
            col = f'has_{noise}'
            if col in model_df.columns:
                with_noise = model_df[model_df[col] == True]
                without_noise = model_df[model_df[col] == False]
                if len(with_noise) > 0 and len(without_noise) > 0:
                    diff = with_noise['wer'].mean() - without_noise['wer'].mean()
                    noise_impacts.append((noise, diff, with_noise['wer'].mean()))

        noise_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        for noise, diff, wer_val in noise_impacts[:3]:
            impact_dir = "Degradation" if diff > 0 else "Improvement"
            print(f"  {noise}: {impact_dir} {abs(diff):.2%} (WER={wer_val:.2%})")

# ===================== Run Evaluation =====================
def run_comprehensive_evaluation(models, test_samples):
    """Run comprehensive evaluation"""
    print("\n🔍 Starting comprehensive evaluation...")

    if not models or not test_samples:
        return []

    all_results = []

    for model_key, model_info in models.items():
        print(f"\n📊 Evaluating {model_info['name']}...")
        print("-" * 50)

        results = []
        success_count = 0

        for i, sample in enumerate(test_samples):
            if (i + 1) % 20 == 0:
                print(f"  Progress: {i+1}/{len(test_samples)}")

            if not os.path.exists(sample["file"]):
                continue

            try:
                transcription = transcribe_with_model(model_info, sample["file"])

                if transcription in ["Audio loading failed", "Transcription error"]:
                    continue

                metrics = calculate_medical_metrics(sample["expected"], transcription)

                result = {
                    "model": model_key,
                    "model_name": model_info['name'],
                    "file": os.path.basename(sample["file"]),
                    "expected": sample["expected"],
                    "predicted": transcription,
                    "snr": sample["snr"],
                    "scene": sample["scene"],
                    "speed_factor": sample["speed_factor"],
                    "speaker": sample["speaker"],
                    "phrase_num": sample["phrase_num"],
                    "has_drone": sample.get("has_drone", False),
                    "has_helicopter": sample.get("has_helicopter", False),
                    "has_weather": sample.get("has_weather", False),
                    "has_weapon": sample.get("has_weapon", False),
                    "has_background": sample.get("has_background", False),
                    "has_radio": sample.get("has_radio", False),
                    "noise_count": sample.get("noise_count", 0),
                    **metrics
                }

                results.append(result)
                success_count += 1

            except Exception as e:
                print(f"❌ Sample {i+1} failed: {e}")
                continue

        if results:
            df_model = pd.DataFrame(results)

            avg_wer = df_model['wer'].mean()
            avg_exact = df_model['exact_match'].mean()
            avg_keyword = df_model['keyword_score'].mean()

            print(f"\n  📈 {model_info['name']} Overall Results:")
            print(f"    • Successful: {success_count}/{len(test_samples)}")
            print(f"    • Average WER: {avg_wer:.2%}")
            print(f"    • Exact match rate: {avg_exact:.2%}")
            print(f"    • Keyword match rate: {avg_keyword:.2%}")

            # Print detailed analysis for this model
            print_detailed_analysis(df_model)

            all_results.extend(results)

    return all_results

# ===================== Create Visualizations =====================
def create_professional_visualizations(df):
    """Create visualization charts"""
    if df.empty:
        return

    output_dir = CONFIG["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    plt.style.use('seaborn-v0_8-darkgrid')

    fig = plt.figure(figsize=(20, 16))

    # 1. Model performance comparison
    ax1 = plt.subplot(3, 3, 1)
    model_perf = df.groupby('model_name').agg({
        'wer': 'mean',
        'exact_match': 'mean',
        'keyword_score': 'mean'
    }).round(4)

    model_perf.plot(kind='bar', ax=ax1)
    ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Score')
    ax1.legend(loc='upper right')
    ax1.tick_params(axis='x', rotation=45)

    # 2. SNR performance heatmap
    ax2 = plt.subplot(3, 3, 2)
    snr_matrix = df.pivot_table(
        index='model_name',
        columns='snr',
        values='wer',
        aggfunc='mean'
    )

    sns.heatmap(
        snr_matrix * 100,
        annot=True,
        fmt='.1f',
        cmap='RdYlGn_r',
        ax=ax2,
        cbar_kws={'label': 'WER (%)'}
    )
    ax2.set_title('WER (%) at Different SNR Levels', fontsize=14, fontweight='bold')

    # 3. Scene performance
    ax3 = plt.subplot(3, 3, 3)
    scene_perf = df.groupby(['model_name', 'scene'])['wer'].mean().unstack()
    scene_perf.plot(kind='bar', ax=ax3)
    ax3.set_title('WER in Different Scenes', fontsize=14, fontweight='bold')
    ax3.set_ylabel('WER')
    ax3.tick_params(axis='x', rotation=45)

    # 4. Noise count impact
    ax4 = plt.subplot(3, 3, 4)
    noise_count_perf = df.groupby(['model_name', 'noise_count'])['wer'].mean().unstack()
    noise_count_perf.plot(marker='o', ax=ax4)
    ax4.set_title('Impact of Noise Count on Performance', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Number of Noise Types')
    ax4.set_ylabel('WER')

    # 5. Speed impact
    ax5 = plt.subplot(3, 3, 5)
    speed_perf = df.groupby(['model_name', 'speed_factor'])['wer'].mean().unstack()
    speed_perf.plot(marker='o', ax=ax5)
    ax5.set_title('Impact of Speed on Performance', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Speed Factor')
    ax5.set_ylabel('WER')

    # 6. Keyword match rate
    ax6 = plt.subplot(3, 3, 6)
    keyword_perf = df.groupby('model_name')['keyword_score'].mean().sort_values()
    keyword_perf.plot(kind='barh', ax=ax6, color='skyblue')
    ax6.set_title('Keyword Match Rate', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Match Rate')

    # 7. Noise type impact heatmap
    ax7 = plt.subplot(3, 3, 7)
    noise_impact = []
    for model_name in df['model_name'].unique():
        model_df = df[df['model_name'] == model_name]
        for noise in ['drone', 'helicopter', 'weather', 'weapon', 'background', 'radio']:
            col = f'has_{noise}'
            if col in model_df.columns:
                with_noise = model_df[model_df[col] == True]['wer'].mean() if len(model_df[model_df[col] == True]) > 0 else np.nan
                without_noise = model_df[model_df[col] == False]['wer'].mean() if len(model_df[model_df[col] == False]) > 0 else np.nan
                if not np.isnan(with_noise) and not np.isnan(without_noise):
                    impact = with_noise - without_noise
                    noise_impact.append({
                        'model': model_name,
                        'noise': noise,
                        'impact': impact
                    })

    if noise_impact:
        impact_df = pd.DataFrame(noise_impact)
        pivot_impact = impact_df.pivot(index='model', columns='noise', values='impact')
        sns.heatmap(pivot_impact, annot=True, fmt='.2%', cmap='RdBu_r', center=0, ax=ax7)
        ax7.set_title('Noise Type Impact (WER Difference)', fontsize=14, fontweight='bold')

    # 8. Exact match rate
    ax8 = plt.subplot(3, 3, 8)
    exact_match_perf = df.groupby('model_name')['exact_match'].mean().sort_values()
    exact_match_perf.plot(kind='barh', ax=ax8, color='lightgreen')
    ax8.set_title('Exact Match Rate', fontsize=14, fontweight='bold')
    ax8.set_xlabel('Match Rate')

    # 9. Summary
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')

    best_model = df.groupby('model_name')['wer'].mean().idxmin()
    best_wer = df.groupby('model_name')['wer'].mean().min()

    # Find the most challenging conditions
    worst_snr = df.groupby('snr')['wer'].mean().idxmax()
    worst_noise = None
    noise_impacts_dict = {}
    for noise in ['drone', 'helicopter', 'weather', 'weapon', 'background', 'radio']:
        col = f'has_{noise}'
        if col in df.columns:
            with_noise = df[df[col] == True]['wer'].mean() if len(df[df[col] == True]) > 0 else 1
            without_noise = df[df[col] == False]['wer'].mean() if len(df[df[col] == False]) > 0 else 0
            if not np.isnan(with_noise) and not np.isnan(without_noise):
                noise_impacts_dict[noise] = with_noise - without_noise

    if noise_impacts_dict:
        worst_noise = max(noise_impacts_dict, key=noise_impacts_dict.get)

    summary = f"""
    Evaluation Summary:

    Best Model: {best_model}
    Best WER: {best_wer:.2%}

    Most Challenging:
    SNR: {worst_snr}dB
    Noise: {worst_noise if worst_noise else 'N/A'}

    Total Test Samples: {len(df)}

    Trained Model Performance:
    WER: {df[df['model_name'] == 'Battlefield Medical Model (Trained)']['wer'].mean():.2%}
    Exact Match: {df[df['model_name'] == 'Battlefield Medical Model (Trained)']['exact_match'].mean():.2%}

    Evaluation Time: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
    """

    ax9.text(0.1, 0.5, summary, fontsize=11,
             verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.suptitle('Battlefield Medical Speech Recognition Model Evaluation Report', fontsize=16, fontweight='bold')
    plt.tight_layout()

    chart_path = os.path.join(output_dir, 'evaluation_report.png')
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"✅ Evaluation report saved to: {chart_path}")

# ===================== Main Program =====================
def main():
    """Main evaluation workflow"""
    print("\nStarting Battlefield Medical Speech Recognition Model Evaluation...")

    # 1. Prepare test data
    test_samples = prepare_balanced_test_data()
    if len(test_samples) < 10:
        print("❌ Insufficient test samples")
        return

    # 2. Load models
    models = load_models_with_fallback()
    if not models:
        return

    # 3. Run evaluation
    results = run_comprehensive_evaluation(models, test_samples)
    if not results:
        return

    # 4. Analyze results
    df = pd.DataFrame(results)

    # 5. Save results
    output_dir = CONFIG["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    results_path = os.path.join(output_dir, 'evaluation_results.csv')
    df.to_csv(results_path, index=False, encoding='utf-8')
    print(f"\n💾 Detailed results saved to: {results_path}")

    # 6. Create visualizations
    create_professional_visualizations(df)

    # 7. Print final summary
    print("\n" + "="*70)
    print("📊 Evaluation Complete!")
    print("="*70)

# Run evaluation
if __name__ == "__main__":
    main()
