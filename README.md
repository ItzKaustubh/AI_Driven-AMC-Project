# AI-Driven Automatic Modulation Classification (AMC) for Cognitive Radio Networks

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_Accelerated-ee4c2c.svg)
![Domain](https://img.shields.io/badge/Domain-Signal_Processing_%7C_Deep_Learning-success.svg)

## 📌 Project Overview
In modern Cognitive Radio networks, the ability to blindly identify the modulation scheme of an intercepted signal is critical for dynamic spectrum allocation and secure communication. Traditional likelihood-based Digital Signal Processing (DSP) methods are computationally heavy and often fail in highly degraded channels. 

This project implements an **end-to-end Deep Learning pipeline** using a **1-Dimensional Convolutional Neural Network (1D-CNN)** to automatically extract mathematical features from raw time-series RF waveforms. The system successfully classifies Amplitude Shift Keying (ASK), Frequency Shift Keying (FSK), and Phase Shift Keying (PSK) signals in heavily distorted Additive White Gaussian Noise (AWGN) environments.

## ⚙️ Proposed AI Architecture
The model (`ModulationCNN`) acts as a highly adaptive digital filter, bypassing the need for manual feature extraction:
* **Feature Extraction:** Three sequential `Conv1d` layers (expanding to 128 channels) process the raw signal to detect subtle amplitude peaks, frequency compression, and phase inversions.
* **Stabilization:** `BatchNorm1d` layers are integrated to stabilize gradients and accelerate convergence despite AWGN interference.
* **Regularization:** A `Dropout` layer (0.5 probability) is applied to prevent the model from overfitting to specific noise signatures.
* **Hardware:** Model trained and evaluated locally utilizing PyTorch with **CUDA acceleration** on an Nvidia RTX 3050 GPU.

---

## 🛠️ Challenges & Optimization: The "Data Collision" Bug
During initial training runs, the model's accuracy hard-capped at exactly **~66.6%**, regardless of how many epochs it trained or how clean the SNR was. 

**The Diagnosis:**
Upon analyzing the synthetic dataset math, I discovered a "data collision." When the randomized binary input was `1`, the default formulas for ASK, FSK, and PSK generated the exact same baseline carrier wave ($1.0 \times \sin(2\pi \times 10 \times t)$). For 50% of the dataset, the classes were physically identical, capping the AI's maximum mathematical probability of success at 50% + (1/3 of 50%) = 66.6%.

<img width="600" height="600" alt="Figure_3" src="https://github.com/user-attachments/assets/2f5fe33a-9f8c-40b6-b65a-99cc9713c6e7" />

**The Engineering Fix:**
I re-engineered the `signal_generator.py` script to ensure absolute mathematical distinction across all states. For example, FSK was expanded to shift between 20Hz and 30Hz, while ASK utilized 0.5 and 1.5 amplitude multipliers. 

After retraining the CNN on the corrected physics, the model successfully bypassed the collision and learned the distinct features, resulting in perfect classification.

<img width="600" height="600" alt="Figure_6" src="https://github.com/user-attachments/assets/2ec9e69b-d0c2-41ed-8f03-473eb316d651" />


---

## 📊 Final Results & Robustness
The model was tested across a dynamic wireless channel, adjusting the Signal-to-Noise Ratio (SNR) from a clean 25dB down to an extreme 0dB. 

* **Clean Channel (5dB - 25dB):** 100% Classification Accuracy.
* **Extreme Noise (0dB):** 99.50% Classification Accuracy.

The deep layers successfully isolated the core carrier mathematics entirely independent of the surrounding Gaussian noise floor.

<img width="800" height="500" alt="Figure_5" src="https://github.com/user-attachments/assets/f39d2f43-164f-48b8-b678-2b793b635fc6" />

---

## 📂 Repository Structure
* `signal_generator.py` - Synthesizes the ASK/FSK/PSK signals and injects adjustable AWGN.
* `model_architecture.py` - Contains the PyTorch 1D-CNN class definition.
* `train.py` - The CUDA-accelerated execution engine for training the network.
* `evaluate.py` - Generates the confusion matrix against an unseen test dataset.
* `snr_sweep.py` - Tests the trained model across multiple noise levels to generate the robustness curve.

## 🚀 How to Run Locally
**1. Clone the repository and set up a virtual environment:**
```bash
git clone [https://github.com/YourUsername/YourRepoName.git](https://github.com/YourUsername/YourRepoName.git)
cd YourRepoName
python -m venv myenv
myenv\Scripts\activate  # Windows
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
pip install numpy matplotlib scipy scikit-learn
python train.py
python evaluate.py    # Generates the Confusion Matrix
python snr_sweep.py   # Generates the Accuracy vs. SNR Curve
