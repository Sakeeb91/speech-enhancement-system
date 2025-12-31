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
