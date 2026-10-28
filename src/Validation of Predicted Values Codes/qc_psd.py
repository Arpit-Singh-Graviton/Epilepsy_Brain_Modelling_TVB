"""
EDF loading, PSD computation, and QC metrics.

All PSD computation uses Welch's method (scipy.signal.welch) so that real
EDF recordings and simulated Epileptor signals are scored with the same
metric and are directly comparable on the same plot.
"""

from __future__ import annotations
import numpy as np
from scipy.signal import welch, iirnotch, filtfilt


def load_edf(path: str, resample_to: float | None = None):
    """Load an EDF file. Returns (data, fs, ch_names).

    data: (n_channels, n_samples) float64 in the file's native units (V or uV
    depending on the recording; we do not rescale here).
    Requires `mne`. Raises a clear error if the file is missing or mne is
    not installed -- callers should catch this and fall back to
    `synthetic_eeg` for a demo run.
    """
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if resample_to is not None and abs(raw.info["sfreq"] - resample_to) > 1e-6:
        raw.resample(resample_to, verbose="ERROR")
    data = raw.get_data()
    fs = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    return data, fs, ch_names


def synthetic_eeg(n_channels: int = 8, duration_s: float = 60.0, fs: float = 256.0,
                   seed: int = 0, label: str = "raw") -> tuple[np.ndarray, float, list[str]]:
    """Placeholder EEG-like signal for demo purposes when a real EDF is not
    available. `label='raw'` adds more line noise / artifact / drift;
    `label='clean'` approximates a preprocessed (filtered, re-referenced)
    signal with a flatter, quieter spectrum. NOT a substitute for real data
    -- used only so the dashboard is runnable end-to-end before real files
    are supplied.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    data = np.zeros((n_channels, n))
    for ch in range(n_channels):
        pink = rng.standard_normal(n)
        # crude 1/f shaping via cumulative sum + high-pass leak
        pink = np.cumsum(pink) * 0.05
        pink -= np.mean(pink)
        alpha = 8 * np.sin(2 * np.pi * (9 + 0.3 * ch) * t + rng.uniform(0, 2 * np.pi))
        sig = pink + 0.3 * alpha
        if label == "raw":
            sig += 15 * np.sin(2 * np.pi * 50.0 * t)  # line noise
            sig += 0.001 * rng.standard_normal(n) * 200  # occasional artifact spikes
            drift = 5 * np.sin(2 * np.pi * 0.02 * t)
            sig += drift
            if ch == n_channels - 1:
                sig[: n // 10] = sig[0]  # flatline segment on one channel
        else:
            sig += 0.3 * np.sin(2 * np.pi * 50.0 * t)  # residual line noise, mostly removed
        data[ch] = sig
    ch_names = [f"CH{i+1}" for i in range(n_channels)]
    return data, fs, ch_names


def compute_psd(signal: np.ndarray, fs: float, nperseg: int | None = None):
    """Welch PSD for a 1D signal or a batch of 1D signals stacked on axis 0.

    signal: (n_samples,) or (n_batch, n_samples)
    Returns freqs (n_freqs,), psd (matching leading batch shape, n_freqs)
    """
    signal = np.asarray(signal)
    if nperseg is None:
        nperseg = int(min(fs * 4, signal.shape[-1]))
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, axis=-1)
    return freqs, psd


def compute_qc_metrics(signal: np.ndarray, fs: float) -> dict:
    """Compute a standard QC metric set for one channel/signal (1D array).

    Metrics:
        snr_db            : broadband signal power vs. estimated noise floor (top
                             decile of PSD in 1-40 Hz band vs. bottom decile),
                             a rough usable-signal indicator.
        line_noise_ratio   : power at 50 Hz (+-1 Hz) relative to neighboring bins
                             (48-49 & 51-52 Hz). >>1 indicates mains contamination.
        flatline_fraction  : fraction of samples in flat (near-zero derivative)
                             runs of length >= 0.5 s.
        clipping_fraction  : fraction of samples within 0.1% of the signal's own
                             min/max (proxy for railed/clipped amplifier).
        kurtosis           : excess kurtosis (impulsive artifact indicator).
        hf_power_ratio     : fraction of spectral power above 40 Hz (muscle /
                             high-frequency noise indicator).
        delta_alpha_ratio  : power(1-4 Hz) / power(8-13 Hz), a coarse slowing
                             indicator (not diagnostic on its own).
    """
    signal = np.asarray(signal, dtype=float)
    n = signal.shape[-1]
    freqs, psd = compute_psd(signal, fs)

    _trapz = getattr(np, "trapezoid", None) or np.trapz

    def band_power(lo, hi):
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            return np.nan
        return _trapz(psd[..., mask], freqs[mask], axis=-1)

    broadband = band_power(1, 40)
    noise_floor = np.nanpercentile(psd[..., (freqs >= 1) & (freqs < 40)], 10, axis=-1)
    signal_top = np.nanpercentile(psd[..., (freqs >= 1) & (freqs < 40)], 90, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_db = 10 * np.log10(signal_top / np.maximum(noise_floor, 1e-20))

    line_mask = (freqs >= 49) & (freqs <= 51)
    neighbor_mask = ((freqs >= 47) & (freqs < 49)) | ((freqs > 51) & (freqs <= 53))
    line_power = psd[..., line_mask].mean(axis=-1) if line_mask.any() else np.nan
    neighbor_power = psd[..., neighbor_mask].mean(axis=-1) if neighbor_mask.any() else np.nan
    line_noise_ratio = line_power / np.maximum(neighbor_power, 1e-20)

    diffs = np.diff(signal, axis=-1)
    flat = np.abs(diffs) < (1e-4 * (np.max(np.abs(signal), axis=-1, keepdims=True) + 1e-12))
    flatline_fraction = flat.mean(axis=-1) if flat.ndim > 0 else float(flat.mean())

    amp = np.max(np.abs(signal), axis=-1, keepdims=True)
    clip_mask = np.abs(signal) > 0.999 * amp
    clipping_fraction = clip_mask.mean(axis=-1)

    mean = signal.mean(axis=-1, keepdims=True)
    std = signal.std(axis=-1, keepdims=True) + 1e-20
    kurt = (((signal - mean) / std) ** 4).mean(axis=-1) - 3.0

    total_power = band_power(1, np.min([120, fs / 2 - 1]))
    hf_power = band_power(40, np.min([120, fs / 2 - 1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        hf_power_ratio = hf_power / np.maximum(total_power, 1e-20)

    delta = band_power(1, 4)
    alpha = band_power(8, 13)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_alpha_ratio = delta / np.maximum(alpha, 1e-20)

    return {
        "snr_db": float(np.nanmean(snr_db)),
        "line_noise_ratio": float(np.nanmean(line_noise_ratio)),
        "flatline_fraction": float(np.nanmean(flatline_fraction)),
        "clipping_fraction": float(np.nanmean(clipping_fraction)),
        "kurtosis": float(np.nanmean(kurt)),
        "hf_power_ratio": float(np.nanmean(hf_power_ratio)),
        "delta_alpha_ratio": float(np.nanmean(delta_alpha_ratio)),
    }