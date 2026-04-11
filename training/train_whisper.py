#!/usr/bin/env python3

from datetime import datetime  # Correct datetime import
import os
import signal
import sys
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback
)
from sklearn.model_selection import train_test_split
from pathlib import Path
import warnings
import librosa
import soundfile as sf
import json
import shutil
import time  # Added time module
warnings.filterwarnings('ignore')

# Configuration parameters - only modify paths and training parameters
CONFIG = {
    "base_path": "/content/drive/MyDrive/battlefield_project",
    "dataset_dir": "/content/drive/MyDrive/battlefield_project/final_dataset",
    "metadata_path": "/content/drive/MyDrive/battlefield_project/metadata_final_enhanced.csv",  # Modified: using correct metadata file
    "model_name": "openai/whisper-small",
    "output_dir": "/content/drive/MyDrive/battlefield_project/battlefield_medical_o7",
    "language": "french",
    "sample_rate": 16000,
    "batch_size": 8,  # Modified: increase batch size if GPU memory allows
    "num_epochs": 1,  # Modified: increased to 3 epochs
    "learning_rate": 5e-6,  # Modified: slightly lowered learning rate
    "max_length": 30 * 16000,
    "eval_steps": 200,
    "save_steps": 200,
    "logging_steps": 50,
    "train_loss_threshold": 0.0005,  # Keep unchanged
    "min_train_improvement": 1e-5,   # Keep unchanged
}

# French medical command text mapping (keep unchanged)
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
    40: "Accouchement traumatique sous feu – hémorragie post-partum",41: "Toxidrome neurotoxique – besoin d'atropine et de pralidoxime",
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

class KeyboardStopCallback(TrainerCallback):
    """Keyboard interrupt callback, allows graceful stop and save"""

    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir
        self.should_stop = False
        self.last_save_step = 0
        self.emergency_save_dir = os.path.join(output_dir, "emergency_saves")

        # Create emergency save directory
        os.makedirs(self.emergency_save_dir, exist_ok=True)

        # Register signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        print("⌨️ Keyboard stop enabled (Ctrl+C to stop and save)")

    def _signal_handler(self, signum, frame):
        print(f"\n{'='*60}")
        print(f"🚨 Received stop signal {signum}, saving model...")
        print(f"{'='*60}")
        self.should_stop = True

    def on_step_end(self, args, state, control, **kwargs):
        if self.should_stop:
            print("🛑 User requested training stop")
            control.should_training_stop = True
            control.save_model = True

            # Immediately save current state
            try:
                # Save current checkpoint
                save_path = os.path.join(self.emergency_save_dir, f"interrupted_step_{state.global_step}")
                self.trainer.save_model(save_path)

                # Save training state
                state_path = os.path.join(save_path, "training_state.json")
                with open(state_path, 'w') as f:
                    json.dump({
                        "global_step": state.global_step,
                        "epoch": state.epoch,
                        "interrupted_at": str(datetime.now()),
                        "loss_history": state.log_history[-10:] if state.log_history else []
                    }, f, indent=2)

                print(f"💾 Emergency saved to: {save_path}")
                print(f"📊 Training steps: {state.global_step}")

            except Exception as e:
                print(f"⚠️ Emergency save failed: {e}")

                # Try simple save
                try:
                    simple_save = os.path.join(self.output_dir, "last_model")
                    self.trainer.model.save_pretrained(simple_save, safe_serialization=True)
                    print(f"💾 Simple save to: {simple_save}")
                except:
                    print("❌ All save attempts failed")

class EnhancedEarlyStoppingCallback(TrainerCallback):
    """Enhanced early stopping callback: monitors training and validation losses, intelligent stop"""

    def __init__(self,
                 early_stopping_patience=3,
                 min_delta=1e-4,
                 train_loss_threshold=0.0005,
                 min_train_improvement=1e-5,
                 best_model_dir="best_model"):
        self.early_stopping_patience = early_stopping_patience
        self.min_delta = min_delta
        self.train_loss_threshold = train_loss_threshold
        self.min_train_improvement = min_train_improvement
        self.best_model_dir = best_model_dir

        self.best_eval_loss = float('inf')
        self.best_train_loss = float('inf')
        self.patience_counter = 0
        self.best_step = 0
        self.low_train_loss_count = 0
        self.stagnation_count = 0
        self.last_train_loss = None

        print(f"🤖 Enhanced early stopping enabled:")
        print(f"  Validation patience: {early_stopping_patience} evaluations")
        print(f"  Training loss threshold: {train_loss_threshold}")
        print(f"  Minimum improvement: {min_delta}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Monitor training loss"""
        if logs and 'loss' in logs:
            current_train_loss = logs['loss']

            # Record best training loss
            if current_train_loss < self.best_train_loss:
                self.best_train_loss = current_train_loss

            # Check if training loss is below threshold
            if current_train_loss < self.train_loss_threshold:
                self.low_train_loss_count += 1
                if self.low_train_loss_count >= 3:  # 3 consecutive times below threshold
                    print(f"🎯 Training loss below {self.train_loss_threshold} for 3 consecutive steps")
                    print(f"   Current training loss: {current_train_loss:.6f}")

                    # Record in state for on_evaluate to use
                    if not hasattr(state, 'very_low_train_loss'):
                        state.very_low_train_loss = True
            else:
                self.low_train_loss_count = 0
                if hasattr(state, 'very_low_train_loss'):
                    delattr(state, 'very_low_train_loss')

            # Check training stagnation
            if self.last_train_loss is not None:
                improvement = self.last_train_loss - current_train_loss
                if improvement < self.min_train_improvement:
                    self.stagnation_count += 1
                    if self.stagnation_count >= 10:  # 10 consecutive steps with little improvement
                        print(f"⚠️ Training stagnated, {self.stagnation_count} consecutive steps with improvement < {self.min_train_improvement}")
                        if not hasattr(state, 'training_stagnated'):
                            state.training_stagnated = True
                else:
                    self.stagnation_count = 0
                    if hasattr(state, 'training_stagnated'):
                        delattr(state, 'training_stagnated')

            self.last_train_loss = current_train_loss

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Monitor validation loss, decide whether to stop"""
        if metrics is None:
            return

        current_eval_loss = metrics.get("eval_loss", None)
        if current_eval_loss is None:
            return

        improvement = self.best_eval_loss - current_eval_loss

        # Condition 1: Significant improvement
        if improvement > self.min_delta:
            self.best_eval_loss = current_eval_loss
            self.patience_counter = 0
            self.best_step = state.global_step

            # Save best model
            self._save_best_model(args, state, current_eval_loss)
            print(f"🏆 New best model! Step {self.best_step}, eval_loss={self.best_eval_loss:.6f}")

            # If validation loss is already very good, reduce patience
            if current_eval_loss < 0.001:
                effective_patience = min(self.early_stopping_patience, 2)
            else:
                effective_patience = self.early_stopping_patience

        else:
            self.patience_counter += 1
            effective_patience = self.early_stopping_patience

        print(f"⏳ Evaluation #{self.patience_counter}/{effective_patience}: "
              f"eval_loss={current_eval_loss:.6f}, best={self.best_eval_loss:.6f}")

        # Triple stop condition check
        stop_reasons = []

        # Condition 1: Validation loss no improvement
        if self.patience_counter >= effective_patience:
            stop_reasons.append(f"Validation loss no improvement for {effective_patience} consecutive evaluations")

        # Condition 2: Training loss extremely low
        if hasattr(state, 'very_low_train_loss') and state.very_low_train_loss:
            stop_reasons.append(f"Training loss extremely low (<{self.train_loss_threshold})")

        # Condition 3: Training stagnated
        if hasattr(state, 'training_stagnated') and state.training_stagnated:
            stop_reasons.append("Training stagnated")

        # If any stop condition is met
        if stop_reasons:
            print(f"\n{'='*60}")
            print(f"🛑 Stop condition triggered:")
            for reason in stop_reasons:
                print(f"  • {reason}")

            print(f"\n📊 Final statistics:")
            print(f"  Best validation loss: {self.best_eval_loss:.6f} (Step {self.best_step})")
            print(f"  Best training loss: {self.best_train_loss:.6f}")
            print(f"{'='*60}")

            control.should_training_stop = True

            # Ensure best model is saved
            if self.best_step > 0:
                self._ensure_best_model_saved(args, state)

    def _save_best_model(self, args, state, eval_loss):
        """Save best model"""
        best_model_path = os.path.join(args.output_dir, self.best_model_dir)

        # Save current checkpoint as best model
        checkpoint_path = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")

        if os.path.exists(checkpoint_path):
            # If best model directory already exists, delete it first
            if os.path.exists(best_model_path):
                shutil.rmtree(best_model_path)

            # Copy checkpoint to best model directory
            shutil.copytree(checkpoint_path, best_model_path)

            # Save best model info
            best_model_info = {
                "best_step": self.best_step,
                "best_eval_loss": self.best_eval_loss,
                "best_train_loss": self.best_train_loss,
                "eval_loss_at_save": eval_loss,
                "saved_at": str(datetime.now()),
                "checkpoint_source": checkpoint_path
            }

            info_path = os.path.join(best_model_path, "best_model_info.json")
            with open(info_path, 'w') as f:
                json.dump(best_model_info, f, indent=2)

    def _ensure_best_model_saved(self, args, state):
        """Ensure best model is saved"""
        best_model_path = os.path.join(args.output_dir, self.best_model_dir)
        if not os.path.exists(best_model_path):
            # Restore from best checkpoint
            best_checkpoint = os.path.join(args.output_dir, f"checkpoint-{self.best_step}")
            if os.path.exists(best_checkpoint):
                shutil.copytree(best_checkpoint, best_model_path)
                print(f"💾 Ensured best model saved to: {best_model_path}")

class SmartSaveCallback(TrainerCallback):
    """Smart save callback: ensures model files are completely saved"""

    def __init__(self):
        self.last_save_time = time.time()  # Use time.time() instead of datetime.now()
        self.save_interval = 600
        print("💾 Smart save enabled")

    def on_save(self, args, state, control, **kwargs):
        """Check file integrity on each save"""
        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")

        if os.path.exists(checkpoint_dir):
            # Check required files
            required_files = [
                "model.safetensors",
                "config.json",
                "preprocessor_config.json",
                "training_args.bin"
            ]

            missing_files = []
            for file in required_files:
                if not os.path.exists(os.path.join(checkpoint_dir, file)):
                    missing_files.append(file)

            if missing_files:
                print(f"⚠️ Checkpoint {state.global_step} missing files: {missing_files}")

                # Try to repair
                try:
                    # Re-save model
                    import torch
                    from safetensors.torch import save_file

                    # Load model weights and re-save
                    model_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
                    if os.path.exists(model_path):
                        state_dict = torch.load(model_path, map_location="cpu")
                        safetensor_path = os.path.join(checkpoint_dir, "model.safetensors")
                        save_file(state_dict, safetensor_path)
                        print(f"✅ Successfully saved model.safetensors")

                except Exception as e:
                    print(f"❌ Repair failed: {e}")

    def on_step_end(self, args, state, control, **kwargs):
        """Periodic forced save"""
        current_time = time.time()
        time_diff = current_time - self.last_save_time

        if time_diff > self.save_interval:
            print(f"⏰ Periodic save triggered ({self.save_interval} second interval)")
            control.should_save = True
            self.last_save_time = current_time

class ProgressCallback(TrainerCallback):
    """Enhanced training progress callback"""

    def __init__(self):
        self.start_time = time.time()
        self.last_log_time = self.start_time

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % args.logging_steps == 0:
            current_time = time.time()
            time_elapsed = current_time - self.last_log_time

            # Get latest loss values
            if hasattr(state, "log_history") and state.log_history:
                latest = state.log_history[-1]
                loss = latest.get("loss", "N/A")
                learning_rate = latest.get("learning_rate", "N/A")

                # Safe formatting
                try:
                    loss_str = f"{float(loss):.6f}" if isinstance(loss, (int, float)) else str(loss)
                    lr_str = f"{float(learning_rate):.2e}" if isinstance(learning_rate, (int, float)) else str(learning_rate)
                    print(f"📈 Step {state.global_step}: loss={loss_str}, lr={lr_str}, "
                          f"time={time_elapsed:.1f}s")
                except (ValueError, TypeError):
                    print(f"📈 Step {state.global_step}: loss={loss}, lr={learning_rate}, "
                          f"time={time_elapsed:.1f}s")

            self.last_log_time = current_time

def load_audio_safe(audio_path, target_sr=16000):
    """Safely load audio file"""
    try:
        audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        audio_tensor = torch.from_numpy(audio).float()

        if audio_tensor.dim() > 1:
            audio_tensor = audio_tensor.mean(dim=0)

        audio_tensor = audio_tensor.squeeze()
        return audio_tensor, target_sr

    except Exception as e:
        print(f"⚠️ Failed to load audio {audio_path}: {e}")
        silence = torch.zeros(target_sr)
        return silence, target_sr

class BattlefieldMedicalDataset(Dataset):
    """Battlefield medical speech dataset - only returns fields needed by the model"""

    def __init__(self, metadata_df, audio_dir, processor):
        self.metadata = metadata_df.reset_index(drop=True)
        self.audio_dir = Path(audio_dir)
        self.processor = processor
        self.sample_rate = CONFIG["sample_rate"]

        print(f"📊 Dataset: {len(self.metadata)} samples")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        try:
            row = self.metadata.iloc[idx]
            audio_file = row['file']
            speech_num = int(row['speech_num'])

            # Get corresponding medical command text
            text = MEDICAL_COMMANDS.get(speech_num, f"Instruction médicale {speech_num}")

            # Load audio
            audio_path = self.audio_dir / audio_file
            if not audio_path.exists():
                print(f"⚠️ File does not exist: {audio_file}")
                return self._create_fallback_sample(text)

            waveform, sr = load_audio_safe(str(audio_path), self.sample_rate)

            # Ensure audio length is appropriate
            if len(waveform) < self.sample_rate:
                padding = torch.zeros(self.sample_rate - len(waveform))
                waveform = torch.cat([waveform, padding])

            # Extract features - Whisper needs input_features
            inputs = self.processor(
                waveform.numpy(),
                sampling_rate=self.sample_rate,
                return_tensors="pt"
            )

            # Process text labels
            labels = self.processor.tokenizer(
                text,
                padding="max_length",
                max_length=128,
                truncation=True,
                return_tensors="pt"
            )

            # Key: only return fields needed by the model
            return {
                "input_features": inputs.input_features.squeeze(0),  # [80, 3000]
                "labels": labels["input_ids"].squeeze(0),  # [128]
            }

        except Exception as e:
            print(f"❌ Error processing sample {idx}: {e}")
            return self._create_fallback_sample("Error")

    def _create_fallback_sample(self, text):
        """Create fallback sample"""
        waveform = torch.zeros(self.sample_rate)

        inputs = self.processor(
            waveform.numpy(),
            sampling_rate=self.sample_rate,
            return_tensors="pt"
        )

        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=128,
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_features": inputs.input_features.squeeze(0),
            "labels": labels["input_ids"].squeeze(0),
        }

class DataCollatorForWhisper:
    """Whisper data collator - properly handles batches"""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        """Collate batch data"""
        # Filter out None
        features = [f for f in features if f is not None]
        if len(features) == 0:
            return None

        # Separate input_features and labels
        input_features = [f["input_features"] for f in features]
        labels = [f["labels"] for f in features]

        # Find max length of input_features
        max_length = max(feat.shape[1] if feat.dim() == 2 else 0 for feat in input_features)

        # Pad input_features
        padded_features = []
        for feat in input_features:
            if feat.dim() == 2:  # [80, L]
                if feat.shape[1] < max_length:
                    # Right padding
                    pad = torch.zeros(80, max_length - feat.shape[1])
                    padded = torch.cat([feat, pad], dim=1)
                else:
                    padded = feat[:, :max_length]
                padded_features.append(padded)
            else:
                # If dimensions are wrong, create an empty one
                padded_features.append(torch.zeros(80, max_length))

        # Stack
        batch_input_features = torch.stack(padded_features).detach()
        batch_labels = torch.stack(labels).detach()

        return {
            "input_features": batch_input_features,
            "labels": batch_labels,
        }

def prepare_datasets():
    """Prepare datasets"""
    print("📁 Preparing datasets...")

    metadata_path = Path(CONFIG["metadata_path"])
    if not metadata_path.exists():
        print(f"❌ Metadata file does not exist: {metadata_path}")
        return None, None

    df = pd.read_csv(metadata_path)
    print(f"✅ Loaded {len(df)} records")
    print(f"  Columns: {list(df.columns)}")

    # Check audio files
    dataset_dir = Path(CONFIG["dataset_dir"])
    if not dataset_dir.exists():
        print(f"❌ Dataset directory does not exist: {dataset_dir}")
        return None, None

    # Check if there are audio files
    audio_files = list(dataset_dir.glob("*.wav"))
    if len(audio_files) == 0:
        print(f"⚠️ No WAV files in dataset directory: {dataset_dir}")
        return None, None

    print(f"  Found {len(audio_files)} audio files")

    # Split dataset
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['speech_num']
    )

    print(f"  Training set: {len(train_df)} samples")
    print(f"  Validation set: {len(val_df)} samples")

    return train_df, val_df

def train_whisper_model():
    """Train Whisper model"""
    print("🎯 Starting battlefield medical speech recognition model training")
    print("=" * 60)
    print("🛡️ Enhanced features:")
    print("  1. Ctrl+C keyboard stop and save")
    print("  2. Intelligent early stopping (monitors training and validation losses)")
    print("  3. Periodic forced save")
    print("  4. File integrity check")
    print("=" * 60)

    # Environment check
    print(f"🔧 Environment check:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Prepare data
    train_df, val_df = prepare_datasets()
    if train_df is None or len(train_df) == 0:
        print("❌ Unable to prepare dataset")
        return

    # Load model and processor
    print("\n🤖 Loading Whisper model and processor...")
    try:
        processor = WhisperProcessor.from_pretrained(
            CONFIG["model_name"],
            language=CONFIG["language"],
            task="transcribe"
        )
        model = WhisperForConditionalGeneration.from_pretrained(CONFIG["model_name"])

        # Set language and task
        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language=CONFIG["language"],
            task="transcribe"
        )
        model.config.forced_decoder_ids = forced_decoder_ids

        # Move model to GPU (if available)
        if torch.cuda.is_available():
            model = model.to("cuda")
            print("  ✅ Model moved to GPU")

        print(f"  ✅ Model loaded successfully: {CONFIG['model_name']}")

    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Create datasets
    print("\n📊 Creating datasets...")
    train_dataset = BattlefieldMedicalDataset(train_df, CONFIG["dataset_dir"], processor)
    val_dataset = BattlefieldMedicalDataset(val_df, CONFIG["dataset_dir"], processor)

    # Test a single sample
    print("\n🧪 Testing a single sample...")
    test_sample = train_dataset[0]
    print(f"  Sample shape: input_features={test_sample['input_features'].shape}, labels={test_sample['labels'].shape}")

    # Create data collator
    data_collator = DataCollatorForWhisper(processor)

    # Training arguments
    print("\n⚙️ Configuring training parameters...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=CONFIG["output_dir"],

        max_grad_norm=1.0,

        # Training settings
        num_train_epochs=CONFIG["num_epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        learning_rate=CONFIG["learning_rate"],
        warmup_steps=100,
        gradient_accumulation_steps=2,
        weight_decay=0.05,

        # Optimizer
        optim="adamw_torch",

        # Mixed precision training
        fp16=torch.cuda.is_available(),

        # Evaluation strategy
        eval_strategy="steps",
        eval_steps=CONFIG["eval_steps"],

        # Save strategy
        save_strategy="steps",
        save_steps=CONFIG["save_steps"],
        save_total_limit=5,  # Increase number of saved checkpoints
        # Ensure saving in safetensors format
        load_best_model_at_end=True,


        # Logging
        logging_strategy="steps",
        logging_steps=CONFIG["logging_steps"],
        report_to="none",

        # Generation settings
        predict_with_generate=True,
        generation_max_length=128,

        # Metrics
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Memory optimization
        gradient_checkpointing=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,

        # Debugging
        logging_first_step=True,



    )

    # Create trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,

        data_collator=data_collator,
    )

     # Create custom save callback to fix preprocessor_config.json issue
    class FixPreprocessorSaveCallback(TrainerCallback):
        """Callback to fix preprocessor_config.json save issue"""

        def __init__(self, processor):
            self.processor = processor
            print("🔧 Preprocessor config save fix enabled")

        def on_save(self, args, state, control, **kwargs):
            """Ensure preprocessor_config.json exists on each save"""
            checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")

            if os.path.exists(checkpoint_dir):
                # Check if preprocessor_config.json exists
                preproc_path = os.path.join(checkpoint_dir, "preprocessor_config.json")
                if not os.path.exists(preproc_path):
                    print(f"📝 Adding preprocessor_config.json to checkpoint {state.global_step}")
                    try:
                        # Save processor config to checkpoint
                        self.processor.save_pretrained(checkpoint_dir)
                        print(f"✅ Added preprocessor_config.json to {checkpoint_dir}")
                    except Exception as e:
                        print(f"⚠️ Unable to save preprocessor config: {e}")

        def on_train_end(self, args, state, control, **kwargs):
            """Ensure final model also has config at end of training"""
            # Ensure best model also has preprocessor_config.json
            best_model_path = os.path.join(args.output_dir, "best_model")
            if os.path.exists(best_model_path):
                preproc_path = os.path.join(best_model_path, "preprocessor_config.json")
                if not os.path.exists(preproc_path):
                    print(f"📝 Adding preprocessor_config.json to best model")
                    try:
                        self.processor.save_pretrained(best_model_path)
                        print(f"✅ Added preprocessor_config.json to best model")
                    except Exception as e:
                        print(f"⚠️ Unable to save preprocessor config for best model: {e}")

            # Ensure final model also has config
            final_model_path = args.output_dir
            preproc_path = os.path.join(final_model_path, "preprocessor_config.json")
            if not os.path.exists(preproc_path):
                print(f"📝 Adding preprocessor_config.json to final model")
                try:
                    self.processor.save_pretrained(final_model_path)
                    print(f"✅ Added preprocessor_config.json to final model")
                except Exception as e:
                    print(f"⚠️ Unable to save preprocessor config for final model: {e}")

    # Add callbacks
    keyboard_callback = KeyboardStopCallback(trainer, CONFIG["output_dir"])
    fix_preproc_callback = FixPreprocessorSaveCallback(processor)

    trainer.add_callback(keyboard_callback)
    trainer.add_callback(fix_preproc_callback)  # Add fix callback
    trainer.add_callback(EnhancedEarlyStoppingCallback(
        early_stopping_patience=3,
        min_delta=1e-4,
        train_loss_threshold=CONFIG["train_loss_threshold"],
        min_train_improvement=CONFIG["min_train_improvement"],
        best_model_dir="best_model"
    ))
    trainer.add_callback(SmartSaveCallback())
    trainer.add_callback(ProgressCallback())

    # Start training
    print("\n🚀 Starting training...")
    print("=" * 60)
    print("💡 Tips:")
    print("  • Press Ctrl+C to stop training and save current progress")
    print("  • Training will automatically stop based on loss")
    print("  • Best model will be automatically saved to 'best_model' directory")
    print("=" * 60)

    try:
        # Train model
        trainer.train()

        # Save final model
        trainer.save_model()
        # Ensure processor is also saved
        processor.save_pretrained(CONFIG["output_dir"])
        print(f"\n💾 Final model saved to: {CONFIG['output_dir']}")

        # Final evaluation
        print("\n📈 Final evaluation...")
        eval_results = trainer.evaluate()
        print("Evaluation metrics:")
        for key, value in eval_results.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.6f}")

    except KeyboardInterrupt:
        print(f"\n{'='*60}")
        print("🎯 Training interrupted by user")
        print("💾 Model automatically saved")
        print(f"{'='*60}")
    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()

    # Check if there's a best model
    best_model_path = os.path.join(CONFIG["output_dir"], "best_model")
    if os.path.exists(best_model_path):
        print(f"\n🏆 Found automatically saved best model: {best_model_path}")

        # Ensure best model also has processor config
        processor.save_pretrained(best_model_path)

        # Load best model info
        info_path = os.path.join(best_model_path, "best_model_info.json")
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                best_info = json.load(f)
            print(f"   Best step: {best_info.get('best_step', 'N/A')}")
            print(f"   Best validation loss: {best_info.get('best_eval_loss', 'N/A'):.6f}")
            print(f"   Best training loss: {best_info.get('best_train_loss', 'N/A'):.6f}")

    # Simple test
    test_trained_model(model, processor, val_dataset)

def test_trained_model(model, processor, dataset):
    """Test trained model"""
    print("\n🧪 Testing trained model...")

    model.eval()

    # Test first 3 samples
    for idx in range(min(3, len(dataset))):
        try:
            sample = dataset[idx]
            input_features = sample["input_features"].unsqueeze(0)

            if torch.cuda.is_available():
                input_features = input_features.to("cuda")

            with torch.no_grad():
                generated_ids = model.generate(input_features)
                prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            print(f"\nSample {idx + 1}:")
            print(f"  Prediction: {prediction}")

        except Exception as e:
            print(f"❌ Error testing sample {idx}: {e}")


def create_test_script():
    """Create test script"""
    test_script = '''import os
import torch
import librosa
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Test model
model_path = "/content/drive/MyDrive/battlefield_project/battlefield_medical_o6/best_model"
test_audio = "/content/drive/MyDrive/battlefield_project/final_dataset/final_01_rachel_sp1.00_light_clean_snr10.wav"

print(f"Loading model: {model_path}")
processor = WhisperProcessor.from_pretrained(model_path)
model = WhisperForConditionalGeneration.from_pretrained(model_path)

if torch.cuda.is_available():
    model = model.to("cuda")
    print("Using GPU")

# Load audio
audio, sr = librosa.load(test_audio, sr=16000)
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")

if torch.cuda.is_available():
    inputs.input_features = inputs.input_features.to("cuda")

# Generate transcription
with torch.no_grad():
    generated_ids = model.generate(inputs.input_features)
    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(f"\\nTranscription result: {transcription}")
'''

    test_script_path = os.path.join(CONFIG["base_path"], "test_trained_model.py")
    with open(test_script_path, 'w') as f:
        f.write(test_script)
    print(f"✅ Test script created: {test_script_path}")

def main():
    """Main function"""
    print("=" * 60)
    print("Battlefield Medical Speech Recognition Model Training (Enhanced)")
    print("=" * 60)

    # Create output directory
    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create emergency save directory
    emergency_dir = output_dir / "emergency_saves"
    emergency_dir.mkdir(exist_ok=True)

    # Save configuration
    config_save_path = output_dir / "training_config.json"
    with open(config_save_path, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"📁 Configuration saved: {config_save_path}")

    # Train model
    train_whisper_model()

    # Create test script
    create_test_script()

    print("\n" + "=" * 60)
    print("✅ Training process completed!")
    print("=" * 60)
    print(f"\n🎯 Next steps:")
    print(f"1. Test model: python {Path(CONFIG['base_path'])/'test_trained_model.py'}")
    print(f"2. Model location: {CONFIG['output_dir']}")
    print(f"3. Best model: {Path(CONFIG['output_dir'])/'best_model'}")
    print(f"4. Emergency saves: {Path(CONFIG['output_dir'])/'emergency_saves'}")
    print(f"5. View logs: {Path(CONFIG['output_dir'])/'trainer_state.json'}")

if __name__ == "__main__":
  main()
