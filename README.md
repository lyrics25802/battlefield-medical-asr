# 🎯 Battlefield Medical French Speech Recognition for Drone Deployment

<div align="center">
  
  [![Python](https://img.shields.io/badge/Python-3.9-blue)]()
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)]()
  [![ONNX](https://img.shields.io/badge/ONNX-Deployed-green)]()
  [![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-4B-red)]()
  [![License](https://img.shields.io/badge/License-MIT-yellow)]()
  
  *Master's Thesis Project | University of Macau | 2026*
  
  [📄 Thesis](#) • [🎥 Demo Video](#) • [📊 Results](#) • [📬 Contact](#)
  
</div>

---

## 📌 **Project Overview**

This is my Master's thesis project: a **real-time French medical speech recognition system** designed for **drone deployment** in battlefield environments. The model achieves **7.0% WER** in extreme noise conditions and runs on **Raspberry Pi** in **<3 seconds**.

### 🎯 **Key Features**
- ✅ Real-time speech recognition on edge devices
- ✅ Robust to battlefield noise (helicopter, weapon, weather)
- ✅ Optimized for drone deployment (Raspberry Pi)
- ✅ French medical vocabulary focus

---

## 🏆 **Key Achievements**

| Metric | Value | Improvement |
|--------|-------|-------------|
| **Word Error Rate (WER)** | **7.0%** | ↓21.7% vs baseline |
| **Exact Match Rate** | **90.0%** | ↑3.4% |
| **Keyword Recognition** | **57.5%** | ↑23x |
| **SNR Levels with 0% WER** | **14/21** | - |

---

## 📊 **Dataset**

### Dataset Statistics
| Attribute | Value |
|-----------|-------|
| **Total Samples** | **50,000** |
| **Speakers** | 5 (2 real + 3 synthetic) |
| **SNR Levels** | 21 (-12dB to +10dB) |
| **Drone Noise Ratio** | **82.8%** |

### Noise Types
```
🛸 drone:      41,385 (82.8%)  ✅ Primary focus
🚁 helicopter: 17,530 (35.1%)  ✅ Good coverage
🌧️ weather:    10,084 (20.2%)  ✅ Good
👥 background:  9,960 (19.9%)  ✅ Good
💥 weapon:      7,507 (15.0%)  ⚠️ Acceptable
📻 radio:       4,848 (9.7%)   ⚠️ Acceptable
```

### Speaker Distribution
```
👤 adam   (synthetic): 10,114 (20.2%)
👤 victor (real):       9,993 (20.0%)
👤 nina   (real):       9,985 (20.0%)
👤 alice  (synthetic):  9,972 (19.9%)
👤 rachel (synthetic):  9,936 (19.9%)
```

---

## 🚀 **Model Performance**

### SNR Robustness
![SNR Performance](results/figures/snr_performance.png)

**Key Finding**: 14 out of 21 SNR levels achieved **0% WER**!

### Noise Type Impact
![Noise Impact](results/figures/noise_impact.png)

### Most Exciting Discovery: **Positive Transfer Effect!**

| Noise Type | With Noise | Without Noise | Improvement |
|------------|------------|---------------|-------------|
| **drone** | 6.56% | 9.44% | **+2.88%** ✓ |
| **helicopter** | 2.45% | 9.50% | **+7.05%** ✓ |
| **weapon** | 2.08% | 7.42% | **+5.34%** ✓ |
| **radio** | 3.36% | 7.33% | **+3.97%** ✓ |

> 💡 **Insight**: Training on drone noise improved performance on ALL noise types!

---

## 💻 **Deployment**

### Optimization Pipeline
```
Original Model → Quantization (60% smaller) → ONNX Export → Raspberry Pi 4B
```

### Performance on Raspberry Pi 4B
| Metric | Value |
|--------|-------|
| **Inference Time** | **< 3 seconds** (for 3s audio) |
| **Model Size** | 60% reduction |
| **Memory Usage** | < 500MB |

### Deployment Scripts
```bash
# Run on Raspberry Pi
cd deployment/raspberry_pi
python3 real_time_asr.py
```

---

## 🛠️ **Tech Stack**

| Category | Tools |
|----------|-------|
| **Framework** | PyTorch, Hugging Face Transformers |
| **Audio Processing** | Librosa, SoundFile, PyAudio |
| **Optimization** | ONNX, Model Quantization |
| **Deployment** | Raspberry Pi 4B, USB Microphone |
| **Development** | Python, Git, Linux |

---

## 📁 **Repository Structure**

```
battlefield-medical-asr/
├── README.md                 # You are here
├── code/
│   ├── data_generation/     # Dataset creation scripts
│   ├── training/            # Model training code
│   └── evaluation/          # Evaluation scripts
├── deployment/
│   ├── onnx_export/         # Model optimization
│   └── raspberry_pi/        # Pi deployment code
├── data/
│   └── dataset_description.md # Dataset details
├── results/
│   ├── figures/             # Performance charts
│   └── evaluation_report.md # Detailed results

```



### Audio Samples
| Scenario | Original | Recognized |
|----------|----------|------------|
| Clean Speech | [Listen](demo/audio_samples/clean.wav) | 100% correct |
| SNR = -5dB | [Listen](demo/audio_samples/noise_-5dB.wav) | 100% correct |
| Helicopter Noise | [Listen](demo/audio_samples/helicopter.wav) | 100% correct |

---

## 📄 **Thesis**

This work is my Master's thesis at University of Macau (2026). 

- [📥 Download Thesis Abstract](thesis_abstract.pdf)
- Full thesis available upon request

---

## 🔮 **Future Work**

- [ ] Improve weather noise robustness (currently 12.57% WER)
- [ ] Reduce real vs synthetic speech gap (4.7% difference)
- [ ] Add more real medical conversations
- [ ] Test on actual drone hardware

---

## 📬 **Contact**

**Your Name**  
Master of Science in Data Science  
University of Macau  

- 📧 Email:1733768025@qq.com/ xlis25802@gmail.com / mc46608@um.edu.mo
- 💼 LinkedIn: [linkedin.com/in/li-xinlu-659b84329](https://linkedin.com/in/li-xinlu-659b84329)
- 🐙 GitHub: [github.com/lyrics25802](https://github.com/lyrics25802)
- 🌐 Portfolio: [yourportfolio.com
](https://lyrics25802.github.io/Personal-portfolio-of-me/#)
---

## 📌 **Citation**

If you find this work useful, please cite:

```
@mastersthesis{yourname2025battlefield,
  title={Battlefield Medical French Speech Recognition for Drone Deployment},
  author={Evie，Lixinlu},
  school={University of Macau},
  year={2026}
}
```

---

## 📜 **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 **Acknowledgements**

- My supervisor, Prof. Dexter, for guidance
- University of Macau for resources
- All speakers who contributed voice data

---

## ⭐ **Star this repo!**

If you find this project useful, please consider giving it a star ⭐
