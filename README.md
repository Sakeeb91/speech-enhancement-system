# Real-Time Speech Enhancement System

A deep learning system for removing background noise from speech while preserving intelligibility and naturalness. Built using the VoiceBank-DEMAND dataset with spectral masking and U-Net architectures.

## Overview

Background noise severely degrades speech quality in video calls, voice recordings, and hearing aids. This project implements the core technology behind products like Krisp, NVIDIA RTX Voice, and Zoom's noise suppression.

## Features

- Multiple architecture options (Spectral Masking Network, U-Net 1D, DCCRN-Lite)
- Real-time capable inference (<10ms per frame)
- Comprehensive audio quality metrics (SI-SNR, PESQ, STOI)
- Data augmentation with variable SNR mixing
- Before/after audio comparison demo

## Audio Processing Pipeline

```
Noisy Audio → STFT → Magnitude/Phase → Neural Network → Enhanced Magnitude
           → Combine with Noisy Phase → iSTFT → Enhanced Audio
```

## Project Structure

```
speech-enhancement-system/
├── data/                     # Dataset directory (not tracked)
├── models/                   # Saved model weights
├── examples/                 # Sample audio files
├── src/
│   ├── audio_utils.py       # STFT, iSTFT, audio I/O
│   ├── dataset.py           # Data loading and augmentation
│   ├── models.py            # SpectralMaskNet, U-Net, DCCRN
│   ├── losses.py            # SI-SNR, spectral losses
│   ├── train.py             # Training loop
│   ├── evaluate.py          # Metrics computation
│   └── inference.py         # Real-time enhancement
├── scripts/
│   ├── download_data.py     # Dataset download
│   └── demo.py              # Interactive demo
├── docs/
│   └── IMPLEMENTATION_PLAN.md
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Sakeeb91/speech-enhancement-system.git
cd speech-enhancement-system

# Install dependencies
pip install -r requirements.txt

# Download VoiceBank-DEMAND dataset
python scripts/download_data.py

# Train model
python src/train.py

# Evaluate and compute metrics
python src/evaluate.py

# Run demo with sample audio
python scripts/demo.py --input examples/noisy.wav --output examples/enhanced.wav
```

## Dataset

**VoiceBank-DEMAND**
- 11,572 training utterances, 824 test utterances
- Clean speech from VCTK corpus (28 speakers)
- Mixed with DEMAND noise dataset at various SNRs
- Download from Edinburgh DataShare

## Model Architectures

### Spectral Masking Network (Recommended for learning)
- Input: Noisy magnitude spectrogram
- LSTM-based temporal modeling
- Output: Multiplicative mask [0, 1]

### U-Net 1D (Waveform domain)
- Encoder-decoder with skip connections
- Processes raw waveform directly
- Higher quality but more compute

## Expected Results

| Metric | Target Range |
|--------|--------------|
| SI-SNR Improvement | 10-15 dB |
| PESQ | 2.5-3.5 |
| STOI | 0.85-0.95 |

## Audio Parameters

```python
SAMPLE_RATE = 16000      # Standard for speech
N_FFT = 512              # ~32ms window
HOP_LENGTH = 128         # ~8ms hop (75% overlap)
```

## Requirements

- Python 3.8+
- PyTorch 1.9+
- See `requirements.txt` for full dependencies

## License

MIT License

## References

- Valentini-Botinhao et al. "Investigating RNN-based speech enhancement methods for noise-robust Text-to-Speech"
- Defossez et al. "Real Time Speech Enhancement in the Waveform Domain"
