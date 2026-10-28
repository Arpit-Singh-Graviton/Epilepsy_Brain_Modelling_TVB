"""
seeg_utils.py
-------------
Shared helpers used across scripts 01-04:
  - A dependency-free EDF(+) reader (no mne/pyedflib required) so this runs
    anywhere numpy/scipy is available.
  - PSD computation and simulated-vs-real spectral "match" metrics, used by
    scripts 01 (synthetic recovery) and 02 (forward validation against real data).

Tested against avg_clean_seeg.edf: 29 SEEG region channels + 1 annotations
channel, 512 Hz, ~166.7 min. If your EDF has a different channel layout,
adjust N_SEEG_CHANNELS below or pass channel_names explicitly.
"""
import numpy as np
from scipy.signal import welch, hilbert
from scipy.stats import pearsonr

EDF_HEADER_BYTES = 256


def read_edf_header(path):
    """Parse the fixed + per-signal EDF header. Returns a dict."""
    with open(path, "rb") as f:
        h = f.read(EDF_HEADER_BYTES)
        nbytes = int(h[184:192].decode().strip())
        nrecords = int(h[236:244].decode().strip())
        duration = float(h[244:252].decode().strip())
        ns = int(h[252:256].decode().strip())

        f.seek(EDF_HEADER_BYTES)
        labels = [f.read(16).decode(errors="replace").strip() for _ in range(ns)]
        f.read(80 * ns)  # transducer type
        f.read(8 * ns)   # physical dimension
        physmin = np.array([float(f.read(8).decode().strip()) for _ in range(ns)])
        physmax = np.array([float(f.read(8).decode().strip()) for _ in range(ns)])
        digmin = np.array([float(f.read(8).decode().strip()) for _ in range(ns)])
        digmax = np.array([float(f.read(8).decode().strip()) for _ in range(ns)])
        f.read(80 * ns)  # prefiltering
        nsamples = [int(f.read(8).decode().strip()) for _ in range(ns)]
        f.read(32 * ns)  # reserved
        assert f.tell() == nbytes, "header size mismatch - non-standard EDF?"

    scale = (physmax - physmin) / (digmax - digmin)
    offset = physmin - digmin * scale
    return dict(
        nbytes=nbytes, nrecords=nrecords, duration=duration, ns=ns,
        labels=labels, nsamples=nsamples, scale=scale, offset=offset,
    )


def load_edf_segment(path, channel_names, t_start_sec=0.0, t_end_sec=None):
    """
    Load a time segment for a chosen list of channels.
    Assumes all requested channels share the same sampling rate (true for
    the 29 SEEG region channels in this dataset).

    Returns (data, fs) where data is shape (n_channels, n_samples).
    """
    hdr = read_edf_header(path)
    labels = hdr["labels"]
    idxs = [labels.index(c) for c in channel_names]
    samp_per_ch = hdr["nsamples"][idxs[0]]
    fs = samp_per_ch / hdr["duration"]
    total_samp_per_rec = sum(hdr["nsamples"])

    rec_start = int(t_start_sec / hdr["duration"])
    rec_end = hdr["nrecords"] if t_end_sec is None else int(np.ceil(t_end_sec / hdr["duration"]))
    rec_end = min(rec_end, hdr["nrecords"])
    n_rec = rec_end - rec_start

    out = np.zeros((len(idxs), n_rec * samp_per_ch), dtype=np.float64)
    with open(path, "rb") as f:
        f.seek(hdr["nbytes"] + rec_start * total_samp_per_rec * 2)
        raw = np.fromfile(f, dtype="<i2", count=n_rec * total_samp_per_rec)
    raw = raw.reshape(n_rec, total_samp_per_rec)
    for out_i, ch in enumerate(idxs):
        off = sum(hdr["nsamples"][:ch])
        block = raw[:, off:off + samp_per_ch].astype(np.float64)
        out[out_i] = (block * hdr["scale"][ch] + hdr["offset"][ch]).ravel()

    # trim to exact requested window
    n_start_sample = int((t_start_sec - rec_start * hdr["duration"]) * fs)
    n_total_samples = int((t_end_sec - t_start_sec) * fs) if t_end_sec is not None else out.shape[1]
    out = out[:, n_start_sample:n_start_sample + n_total_samples]
    return out, fs


# ---------------------------------------------------------------------------
# PSD / spectral matching metrics (real vs. simulated)
# ---------------------------------------------------------------------------

BANDS = {
    "delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
    "beta": (13, 30), "gamma_low": (30, 80), "gamma_high": (80, 150),
}


def compute_psd(x, fs, nperseg=None):
    """Welch PSD. x: 1D array."""
    if nperseg is None:
        nperseg = min(len(x), int(fs * 4))  # 4-second windows by default
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, detrend="constant")
    return freqs, psd


_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy >=2.0 renamed trapz


def band_power(freqs, psd, band):
    lo, hi = band
    mask = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return np.nan
    return _trapz(psd[mask], freqs[mask])


def psd_match_metrics(x_real, x_sim, fs, nperseg=None):
    """
    Compare a real and a simulated 1D signal in the frequency domain.
    Returns a dict of metrics - this is the function scripts 01 and 02 call
    per-channel and then average.
    """
    freqs_r, psd_r = compute_psd(x_real, fs, nperseg)
    freqs_s, psd_s = compute_psd(x_sim, fs, nperseg)
    assert np.allclose(freqs_r, freqs_s), "PSDs must share a frequency axis"
    freqs = freqs_r

    eps = 1e-12
    log_r, log_s = np.log10(psd_r + eps), np.log10(psd_s + eps)

    # 1. correlation of log-PSD shape (scale-invariant - cares about spectral shape)
    log_psd_corr, _ = pearsonr(log_r, log_s)

    # 2. RMSE of log-PSD (cares about absolute power match too)
    log_psd_rmse = float(np.sqrt(np.mean((log_r - log_s) ** 2)))

    # 3. Jensen-Shannon divergence between normalized PSDs treated as distributions
    p = psd_r / (psd_r.sum() + eps)
    q = psd_s / (psd_s.sum() + eps)
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log((a + eps) / (b + eps)), 0))
    js_div = float(0.5 * kl(p, m) + 0.5 * kl(q, m))

    # 4. per-band power ratio (sim/real), in dB - shows *where* the mismatch is
    band_ratio_db = {}
    for name, b in BANDS.items():
        pr, ps = band_power(freqs, psd_r, b), band_power(freqs, psd_s, b)
        band_ratio_db[name] = float(10 * np.log10((ps + eps) / (pr + eps)))

    # 5. amplitude-envelope correlation (Hilbert) - a common iEEG similarity metric,
    #    complements PSD by checking temporal (not just spectral) similarity
    n = min(len(x_real), len(x_sim))
    env_r = np.abs(hilbert(x_real[:n]))
    env_s = np.abs(hilbert(x_sim[:n]))
    env_corr, _ = pearsonr(env_r, env_s)

    return dict(
        log_psd_corr=float(log_psd_corr),
        log_psd_rmse=log_psd_rmse,
        js_divergence=js_div,
        band_power_ratio_db=band_ratio_db,
        envelope_corr=float(env_corr),
        # single composite score in [0,1], higher = better match - convenient
        # for ranking methods; weights are a reasonable default, tune freely
        composite_match_score=float(
            0.4 * max(0, log_psd_corr) + 0.3 * max(0, env_corr) +
            0.3 * np.exp(-js_div)
        ),
    )
