# Implementation Plan: Real-Time Speech Enhancement System

## Expert Role: Audio/DSP ML Engineer

This role is optimal because:
- Audio signal processing requires deep understanding of spectral analysis (STFT, phase)
- Real-time constraints demand efficient architecture design
- Perceptual quality metrics (PESQ, STOI) require domain expertise
- Balancing quality vs. latency is a core DSP engineering challenge

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Real-Time Speech Enhancement System                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                      │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  VoiceBank-     │    │   Audio Loader  │    │   Data          │         │
│  │  DEMAND Dataset │───▶│   (soundfile)   │───▶│   Augmentation  │         │
│  │  11K+ utterances│    │                 │    │   (SNR mixing)  │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       PREPROCESSING LAYER                                    │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  Resampling     │    │     STFT        │    │  Magnitude/     │         │
│  │  (to 16kHz)     │───▶│  (512, 128)     │───▶│  Phase Split    │         │
│  │                 │    │  Hann window    │    │                 │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                          ┌───────────┴───────────┐
                          ▼                       ▼
┌─────────────────────────────────┐   ┌─────────────────────────────────────┐
│   SPECTRAL MASKING APPROACH     │   │      WAVEFORM APPROACH              │
│  ┌─────────────────┐           │   │   ┌─────────────────┐               │
│  │ Input: Noisy    │           │   │   │  Input: Noisy   │               │
│  │ Magnitude       │           │   │   │  Waveform       │               │
│  │ (257 × T)       │           │   │   │  (samples,)     │               │
│  └────────┬────────┘           │   │   └────────┬────────┘               │
│           │                    │   │            │                         │
│           ▼                    │   │            ▼                         │
│  ┌─────────────────┐           │   │   ┌─────────────────┐               │
│  │ Linear + LSTM   │           │   │   │    U-Net 1D     │               │
│  │ (Bi-directional)│           │   │   │  (Enc-Dec)      │               │
│  └────────┬────────┘           │   │   └────────┬────────┘               │
│           │                    │   │            │                         │
│           ▼                    │   │            ▼                         │
│  ┌─────────────────┐           │   │   ┌─────────────────┐               │
│  │ Mask [0,1]      │           │   │   │ Enhanced        │               │
│  │ × Noisy Mag     │           │   │   │ Waveform        │               │
│  └────────┬────────┘           │   │   └────────┬────────┘               │
│           │                    │   │            │                         │
│           ▼                    │   └────────────┼───────────────────────┘
│  ┌─────────────────┐                            │
│  │ + Noisy Phase   │                            │
│  │ → iSTFT         │                            │
│  └────────┬────────┘                            │
└───────────┼─────────────────────────────────────┘
            │                                      │
            └──────────────┬───────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          LOSS COMPUTATION                                    │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  SI-SNR Loss    │    │  Spectral L1    │    │  Multi-Res      │         │
│  │  (waveform)     │    │  (magnitude)    │    │  STFT Loss      │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         EVALUATION LAYER                                     │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  SI-SNR (dB)    │    │  PESQ           │    │  STOI           │         │
│  │  Improvement    │    │  (1.0 - 4.5)    │    │  (0 - 1)        │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Technology Selection

| Component | Choice | Rationale | Fallback |
|-----------|--------|-----------|----------|
| Audio I/O | `soundfile` + `torchaudio` | Fast, reliable, format support | `librosa` |
| STFT | `torch.stft` | GPU-accelerated, autograd | `scipy.signal` |
| Deep Learning | `PyTorch` | Flexible, well-documented | TensorFlow |
| PESQ Metric | `pesq` library | Standard ITU-T P.862 | - |
| STOI Metric | `pystoi` library | Standard intelligibility measure | - |
| Visualization | `matplotlib` | Free, publication quality | - |

---

## Phased Implementation Plan

### Phase 1: Data Foundation (Days 1-2)

**Scope:**
- Set up VoiceBank-DEMAND dataset access
- Implement audio loading and preprocessing
- Create data augmentation pipeline

**Deliverables:**
- `scripts/download_data.py`
- `src/audio_utils.py`
- `src/dataset.py`

**Definition of Done:**
- [ ] Dataset download instructions verified
- [ ] Audio files load at correct sample rate (16kHz)
- [ ] STFT/iSTFT round-trip preserves audio
- [ ] Data augmentation with variable SNR mixing works
- [ ] PyTorch Dataset class returns (noisy, clean) pairs

**Technical Challenges:**
- Dataset requires manual download (Edinburgh DataShare)
- Memory management for long audio files
- Proper STFT parameters for speech

**Code Skeleton:**
```python
# src/audio_utils.py
import torch
import torchaudio

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 512

def load_audio(path: str, target_sr: int = SAMPLE_RATE):
    """Load and resample audio file."""
    waveform, sr = torchaudio.load(path)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
    return waveform.squeeze(0)

def stft(waveform: torch.Tensor) -> torch.Tensor:
    """Compute Short-Time Fourier Transform."""
    window = torch.hann_window(WIN_LENGTH)
    return torch.stft(waveform, N_FFT, HOP_LENGTH, WIN_LENGTH,
                      window=window, return_complex=True)

def istft(spec: torch.Tensor) -> torch.Tensor:
    """Compute inverse STFT."""
    window = torch.hann_window(WIN_LENGTH)
    return torch.istft(spec, N_FFT, HOP_LENGTH, WIN_LENGTH, window=window)

def magnitude_phase(spec: torch.Tensor):
    """Split complex spectrogram into magnitude and phase."""
    return torch.abs(spec), torch.angle(spec)

def reconstruct(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Reconstruct complex spectrogram from magnitude and phase."""
    return magnitude * torch.exp(1j * phase)
```

---

### Phase 2: Model Architecture - Spectral Masking (Days 3-4)

**Scope:**
- Implement Spectral Masking Network (LSTM-based)
- Create training-ready model class
- Implement mask application logic

**Deliverables:**
- `src/models.py` (SpectralMaskNet)

**Definition of Done:**
- [ ] Model forward pass works with batch input
- [ ] Output mask is in [0, 1] range (sigmoid)
- [ ] Model parameter count reasonable (<5M)
- [ ] Can process variable-length input

**Code Skeleton:**
```python
# src/models.py
import torch
import torch.nn as nn

class SpectralMaskNet(nn.Module):
    """LSTM-based spectral masking network."""

    def __init__(self, n_fft: int = 512, hidden_size: int = 512):
        super().__init__()
        input_size = n_fft // 2 + 1  # 257 for n_fft=512

        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2
        )

        self.decoder = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, input_size),
            nn.Sigmoid()  # Mask in [0, 1]
        )

    def forward(self, noisy_mag: torch.Tensor) -> torch.Tensor:
        """
        Args:
            noisy_mag: (batch, freq_bins, time_frames)
        Returns:
            mask: (batch, freq_bins, time_frames)
        """
        # (batch, freq, time) -> (batch, time, freq)
        x = noisy_mag.transpose(1, 2)

        x = self.encoder(x)
        x, _ = self.lstm(x)
        mask = self.decoder(x)

        # (batch, time, freq) -> (batch, freq, time)
        return mask.transpose(1, 2)
```

---

### Phase 3: Model Architecture - U-Net 1D (Days 5-6)

**Scope:**
- Implement U-Net architecture for waveform domain
- Add skip connections between encoder and decoder
- Test with variable-length inputs

**Deliverables:**
- `src/models.py` (UNet1D)

**Definition of Done:**
- [ ] Encoder-decoder with skip connections works
- [ ] Output shape matches input shape
- [ ] Model handles different input lengths
- [ ] Parameter count under control

**Code Skeleton:**
```python
class UNet1D(nn.Module):
    """U-Net for waveform-domain speech enhancement."""

    def __init__(self, in_channels: int = 1):
        super().__init__()

        # Encoder
        self.enc1 = self._encoder_block(in_channels, 64, 15)
        self.enc2 = self._encoder_block(64, 128, 5)
        self.enc3 = self._encoder_block(128, 256, 3)
        self.enc4 = self._encoder_block(256, 512, 3)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv1d(512, 1024, 3, padding=1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )

        # Decoder with skip connections
        self.dec4 = self._decoder_block(1024, 512, 3)
        self.dec3 = self._decoder_block(512 + 512, 256, 3)
        self.dec2 = self._decoder_block(256 + 256, 128, 5)
        self.dec1 = self._decoder_block(128 + 128, 64, 15)

        # Output
        self.output = nn.Conv1d(64 + 64, 1, 1)

    def _encoder_block(self, in_ch, out_ch, kernel):
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel//2),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2),
            nn.MaxPool1d(2)
        )

    def _decoder_block(self, in_ch, out_ch, kernel):
        return nn.Sequential(
            nn.ConvTranspose1d(in_ch, out_ch, 2, stride=2),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        # x: (batch, 1, samples)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b = self.bottleneck(e4)

        d4 = self.dec4(b)
        d3 = self.dec3(torch.cat([d4, e4], dim=1))
        d2 = self.dec2(torch.cat([d3, e3], dim=1))
        d1 = self.dec1(torch.cat([d2, e2], dim=1))

        return self.output(torch.cat([d1, e1], dim=1))
```

---

### Phase 4: Loss Functions (Day 7)

**Scope:**
- Implement SI-SNR loss for waveform models
- Implement spectral loss for masking models
- Create combined loss function

**Deliverables:**
- `src/losses.py`

**Definition of Done:**
- [ ] SI-SNR loss computes correctly (verify with known values)
- [ ] Spectral loss handles edge cases
- [ ] Losses are differentiable (autograd works)

**Code Skeleton:**
```python
# src/losses.py
import torch
import torch.nn.functional as F

def si_snr_loss(estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Scale-Invariant Signal-to-Noise Ratio loss.

    Args:
        estimate: Enhanced signal (batch, samples)
        target: Clean signal (batch, samples)

    Returns:
        Negative SI-SNR (to minimize)
    """
    # Zero-mean
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    # Compute SI-SNR
    dot = (estimate * target).sum(dim=-1, keepdim=True)
    s_target_energy = (target ** 2).sum(dim=-1, keepdim=True)
    proj = dot * target / (s_target_energy + 1e-8)

    noise = estimate - proj

    si_snr = 10 * torch.log10(
        (proj ** 2).sum(dim=-1) / ((noise ** 2).sum(dim=-1) + 1e-8) + 1e-8
    )

    return -si_snr.mean()  # Negative because we minimize


def spectral_loss(est_mag: torch.Tensor,
                  clean_mag: torch.Tensor,
                  alpha: float = 0.5) -> torch.Tensor:
    """Combined L1 and log-spectral loss.

    Args:
        est_mag: Enhanced magnitude spectrogram
        clean_mag: Clean magnitude spectrogram
        alpha: Weight between L1 and log losses

    Returns:
        Combined loss value
    """
    l1 = F.l1_loss(est_mag, clean_mag)
    log_loss = F.mse_loss(
        torch.log(est_mag + 1e-8),
        torch.log(clean_mag + 1e-8)
    )
    return alpha * l1 + (1 - alpha) * log_loss
```

---

### Phase 5: Training Pipeline (Days 8-9)

**Scope:**
- Implement PyTorch training loop
- Add learning rate scheduling
- Add gradient clipping
- Implement checkpointing

**Deliverables:**
- `src/train.py`

**Definition of Done:**
- [ ] Training loop runs without errors
- [ ] Loss decreases over epochs
- [ ] Checkpoints saved at best validation loss
- [ ] Training can resume from checkpoint
- [ ] Logs show progress (tqdm + metrics)

**Training Configuration:**
```python
config = {
    'batch_size': 16,
    'learning_rate': 0.0001,
    'epochs': 100,
    'patience': 10,
    'lr_patience': 5,
    'lr_factor': 0.5,
    'grad_clip': 5.0,
    'segment_length': 32000,  # 2 seconds
}
```

---

### Phase 6: Evaluation Metrics (Day 10)

**Scope:**
- Implement SI-SNR improvement calculation
- Integrate PESQ evaluation
- Integrate STOI evaluation
- Create evaluation pipeline

**Deliverables:**
- `src/evaluate.py`

**Definition of Done:**
- [ ] SI-SNR improvement computed correctly
- [ ] PESQ scores computed for test set
- [ ] STOI scores computed for test set
- [ ] Results saved to CSV/JSON
- [ ] Comparison plots generated

**Code Skeleton:**
```python
# src/evaluate.py
from pesq import pesq
from pystoi import stoi
import numpy as np

def compute_si_snr(clean: np.ndarray, enhanced: np.ndarray) -> float:
    """Compute SI-SNR in dB."""
    clean = clean - clean.mean()
    enhanced = enhanced - enhanced.mean()

    dot = np.sum(clean * enhanced)
    s_target = dot * clean / (np.sum(clean ** 2) + 1e-8)
    e_noise = enhanced - s_target

    return 10 * np.log10(np.sum(s_target ** 2) / (np.sum(e_noise ** 2) + 1e-8))


def evaluate_sample(clean: np.ndarray, noisy: np.ndarray,
                    enhanced: np.ndarray, sr: int = 16000) -> dict:
    """Compute all metrics for a single sample."""
    return {
        'si_snr_noisy': compute_si_snr(clean, noisy),
        'si_snr_enhanced': compute_si_snr(clean, enhanced),
        'si_snr_improvement': compute_si_snr(clean, enhanced) - compute_si_snr(clean, noisy),
        'pesq_noisy': pesq(sr, clean, noisy, 'wb'),
        'pesq_enhanced': pesq(sr, clean, enhanced, 'wb'),
        'stoi_noisy': stoi(clean, noisy, sr),
        'stoi_enhanced': stoi(clean, enhanced, sr),
    }
```

---

### Phase 7: Inference and Demo (Days 11-12)

**Scope:**
- Create production inference class
- Implement streaming inference capability
- Build interactive demo script

**Deliverables:**
- `src/inference.py`
- `scripts/demo.py`

**Definition of Done:**
- [ ] Inference class processes any-length audio
- [ ] Processing time <10ms per frame
- [ ] Demo plays before/after comparison
- [ ] Handles edge cases (silence, very short files)

**Code Skeleton:**
```python
# src/inference.py
import torch
import numpy as np
from audio_utils import load_audio, stft, istft, magnitude_phase, reconstruct

class SpeechEnhancer:
    """Production-ready speech enhancement."""

    def __init__(self, model_path: str, model_type: str = 'spectral',
                 device: str = 'auto'):
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        self.model = self._load_model(model_path, model_type)
        self.model_type = model_type

    def enhance(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Enhance speech by removing background noise.

        Args:
            audio: Input audio waveform
            sr: Sample rate (will resample if not 16kHz)

        Returns:
            Enhanced audio waveform
        """
        # Convert to tensor
        waveform = torch.FloatTensor(audio)

        if self.model_type == 'spectral':
            return self._enhance_spectral(waveform)
        else:
            return self._enhance_waveform(waveform)

    def _enhance_spectral(self, waveform: torch.Tensor) -> np.ndarray:
        """Spectral masking enhancement."""
        spec = stft(waveform)
        mag, phase = magnitude_phase(spec)

        with torch.no_grad():
            mag = mag.unsqueeze(0).to(self.device)
            mask = self.model(mag)
            enhanced_mag = mag * mask

        enhanced_spec = reconstruct(enhanced_mag.squeeze(0), phase)
        return istft(enhanced_spec).numpy()

    def enhance_file(self, input_path: str, output_path: str):
        """Enhance audio file and save result."""
        import soundfile as sf
        audio = load_audio(input_path)
        enhanced = self.enhance(audio.numpy())
        sf.write(output_path, enhanced, 16000)
```

---

## Risk Assessment

| Risk | Likelihood | Impact | Early Warning | Mitigation |
|------|------------|--------|---------------|------------|
| Dataset download issues | High | High | 404 errors, slow download | Provide alternative links, mirror data |
| Poor PESQ scores | Medium | High | PESQ < 2.5 | Tune loss weights, add perceptual loss |
| GPU memory issues | Medium | Medium | CUDA OOM | Reduce batch size, segment length |
| Phase artifacts | Medium | Medium | Metallic sound in output | Use Griffin-Lim or phase estimation |
| Slow inference | Low | High | >10ms per frame | Model pruning, ONNX export |

---

## Testing Strategy

### Unit Tests
- `test_audio_utils.py`: STFT/iSTFT round-trip, resampling
- `test_losses.py`: SI-SNR computation against known values
- `test_models.py`: Forward pass shapes, gradient flow

### Integration Tests
- End-to-end enhancement pipeline
- Metric computation on sample data

### Audio Quality Tests
- Listen to enhanced samples
- A/B comparison with noisy input

### First Three Tests to Write:
```python
# tests/test_audio_utils.py

def test_stft_istft_roundtrip():
    """Verify STFT/iSTFT preserves signal."""
    signal = torch.randn(16000)  # 1 second
    spec = stft(signal)
    reconstructed = istft(spec)
    # Allow small numerical error
    assert torch.allclose(signal, reconstructed[:len(signal)], atol=1e-5)

def test_si_snr_perfect_reconstruction():
    """SI-SNR should be very high for identical signals."""
    signal = torch.randn(16000)
    si_snr = compute_si_snr(signal.numpy(), signal.numpy())
    assert si_snr > 30  # Should be effectively infinite

def test_model_output_shape():
    """Model output shape should match input."""
    model = SpectralMaskNet()
    input_mag = torch.randn(2, 257, 100)  # batch=2, freq=257, time=100
    output = model(input_mag)
    assert output.shape == input_mag.shape
```

---

## First Concrete Task

**File to create:** `src/audio_utils.py`

**Function signatures:**
```python
def load_audio(path: str, target_sr: int = 16000) -> torch.Tensor
def stft(waveform: torch.Tensor) -> torch.Tensor
def istft(spec: torch.Tensor) -> torch.Tensor
def magnitude_phase(spec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]
```

**Starter code:**
```python
#!/usr/bin/env python3
"""Audio utilities for speech enhancement."""

import torch
import torchaudio
from typing import Tuple

# Audio parameters
SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 512


def load_audio(path: str, target_sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Load audio file and resample to target sample rate.

    Args:
        path: Path to audio file
        target_sr: Target sample rate (default 16kHz)

    Returns:
        Audio waveform as 1D tensor
    """
    waveform, sr = torchaudio.load(path)

    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if necessary
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)

    return waveform.squeeze(0)


def stft(waveform: torch.Tensor) -> torch.Tensor:
    """Compute Short-Time Fourier Transform.

    Args:
        waveform: Input audio (samples,)

    Returns:
        Complex spectrogram (freq_bins, time_frames)
    """
    window = torch.hann_window(WIN_LENGTH, device=waveform.device)
    return torch.stft(
        waveform,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window,
        return_complex=True
    )


def istft(spec: torch.Tensor) -> torch.Tensor:
    """Compute inverse STFT.

    Args:
        spec: Complex spectrogram (freq_bins, time_frames)

    Returns:
        Reconstructed waveform
    """
    window = torch.hann_window(WIN_LENGTH, device=spec.device)
    return torch.istft(
        spec,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=window
    )


def magnitude_phase(spec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split complex spectrogram into magnitude and phase.

    Args:
        spec: Complex spectrogram

    Returns:
        Tuple of (magnitude, phase)
    """
    return torch.abs(spec), torch.angle(spec)


def reconstruct(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Reconstruct complex spectrogram from magnitude and phase.

    Args:
        magnitude: Magnitude spectrogram
        phase: Phase spectrogram

    Returns:
        Complex spectrogram
    """
    return magnitude * torch.exp(1j * phase)


if __name__ == '__main__':
    # Quick test
    test_signal = torch.randn(16000)
    spec = stft(test_signal)
    mag, phase = magnitude_phase(spec)
    recon_spec = reconstruct(mag, phase)
    recon_signal = istft(recon_spec)
    print(f"Original shape: {test_signal.shape}")
    print(f"Spectrogram shape: {spec.shape}")
    print(f"Reconstructed shape: {recon_signal.shape}")
    error = torch.mean((test_signal - recon_signal[:len(test_signal)]) ** 2)
    print(f"Reconstruction MSE: {error:.2e}")
```

**Verification:**
```bash
python src/audio_utils.py
# Should print shapes and very small reconstruction error
```

**First commit message:**
```
Add audio utilities with STFT/iSTFT functions

Implement core audio processing functions for speech enhancement:
- load_audio with resampling support
- STFT and inverse STFT
- Magnitude/phase decomposition
```
