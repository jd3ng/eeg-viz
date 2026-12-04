"""EDF feature extraction using the project's supplied EEG algorithms."""

import os
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np


FREQUENCY_BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 12),
    "Beta": (12, 30),
    "Gamma": (30, 60),
}
REGIONS = {
    "Frontal": ("FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"),
    "Central": ("C3", "C4", "CZ"),
    "Temporal": ("T3", "T4", "T5", "T6"),
    "Parietal": ("P3", "P4", "PZ"),
    "Occipital": ("O1", "O2"),
}
ELECTRODES = sorted({electrode for group in REGIONS.values() for electrode in group})
GC_ELECTRODES = list(dict.fromkeys(
    electrode for group in REGIONS.values() for electrode in group
))
PAIRS = [
    (ELECTRODES[i], ELECTRODES[j])
    for i in range(len(ELECTRODES))
    for j in range(i + 1, len(ELECTRODES))
]
GC_PAIRS = [
    (GC_ELECTRODES[i], GC_ELECTRODES[j])
    for i in range(len(GC_ELECTRODES))
    for j in range(i + 1, len(GC_ELECTRODES))
]
VAR_ORDER = 15
NFFT_WELCH = 512
PDC_NFFT = 512


def _finite_mean(values):
    finite = []
    for value in values:
        if value is None:
            continue
        numeric = float(value)
        if math.isfinite(numeric):
            finite.append(numeric)
    return float(np.mean(finite)) if finite else None


def _report_progress(progress_callback, message):
    if progress_callback is not None:
        progress_callback(message)


def _load_preprocessed(edf_path):
    import mne
    from scipy.signal import detrend

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    raw.rename_channels({name: name.strip().upper() for name in raw.ch_names})
    available = set(raw.ch_names)
    picks = [name for name in ELECTRODES if name in available]
    if len(picks) < 2:
        raise ValueError("fewer than two required EEG channels were found")

    raw.pick(picks)
    sfreq = float(raw.info["sfreq"])
    nyquist = sfreq / 2
    high_cutoff = min(60.0, nyquist - 0.5)
    if high_cutoff <= 0.5:
        raise ValueError("sampling frequency is too low for the 0.5-60 Hz pipeline")
    if 60 < nyquist:
        raw.notch_filter(freqs=[60], verbose="ERROR")
    raw.filter(
        0.5,
        high_cutoff,
        fir_design="firwin",
        verbose="ERROR"
    )
    data = detrend(raw.get_data(), axis=1)
    if data.shape[1] < 1024:
        raise ValueError("recording must contain at least 1024 samples")
    return data, sfreq, list(raw.ch_names)


def _coherence_bands(x, y, sfreq):
    from scipy.signal import coherence

    freqs, values = coherence(x, y, fs=sfreq, nperseg=NFFT_WELCH)
    return {
        band: float(np.mean(values[(freqs >= low) & (freqs <= high)]))
        if np.any((freqs >= low) & (freqs <= high)) else None
        for band, (low, high) in FREQUENCY_BANDS.items()
    }


def _dai_bands(x, y, sfreq):
    from statsmodels.tsa.api import VAR

    result = {band: None for band in FREQUENCY_BANDS}
    try:
        model = VAR(np.column_stack((x, y)))
        coefficients = np.asarray(model.fit(VAR_ORDER).coefs)
    except (ValueError, np.linalg.LinAlgError):
        return result
    if coefficients.ndim != 3 or not coefficients.shape[0]:
        return result

    frequencies = np.linspace(0, sfreq / 2, PDC_NFFT)
    lags = np.arange(1, coefficients.shape[0] + 1)
    exponentials = np.exp(
        -2j * np.pi * frequencies[:, None] * lags[None, :] / sfreq
    )
    transfer = (
        np.eye(2, dtype=complex)[None, :, :]
        - np.einsum("fk,kij->fij", exponentials, coefficients)
    )
    magnitude = np.abs(transfer)
    denominator = np.sqrt(np.sum(magnitude ** 2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        forward = magnitude[:, 1, 0] / denominator[:, 0]
        backward = magnitude[:, 0, 1] / denominator[:, 1]
        dai = (forward - backward) / (forward + backward)

    for band, (low, high) in FREQUENCY_BANDS.items():
        mask = (frequencies >= low) & (frequencies <= high)
        values = dai[mask]
        values = values[np.isfinite(values)]
        if values.size:
            result[band] = float(np.mean(values))
    return result


def _plv_bands(data, sfreq, channel_index, progress_callback=None):
    import mne
    from scipy.signal import hilbert

    results = {band: {} for band in FREQUENCY_BANDS}
    for band, (low, high) in FREQUENCY_BANDS.items():
        _report_progress(progress_callback, f"Calculating PLV - {band} band")
        if high >= sfreq / 2:
            raise ValueError(
                f"sampling frequency {sfreq:g} Hz cannot support the {band} PLV band"
            )
        filtered = mne.filter.filter_data(
            data, sfreq, low, high, verbose=False
        )
        phase = np.angle(hilbert(filtered, axis=1))
        for first, second in PAIRS:
            if first not in channel_index or second not in channel_index:
                continue
            i, j = channel_index[first], channel_index[second]
            value = np.abs(np.mean(np.exp(1j * (phase[i] - phase[j]))))
            results[band][f"{first}-{second}"] = float(value)
    return results


def _ar_residual_variance(signal):
    if len(signal) <= VAR_ORDER:
        return None
    target = signal[VAR_ORDER:]
    design = np.column_stack([
        np.ones(len(target)),
        *[signal[VAR_ORDER - lag:-lag] for lag in range(1, VAR_ORDER + 1)]
    ])
    try:
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    residuals = target - design @ coefficients
    return float(np.mean(residuals ** 2))


def _gc_dai_pair(data, channel_index, restricted, source, target):
    source_signal = data[channel_index[source]]
    target_signal = data[channel_index[target]]
    pair = np.column_stack((source_signal, target_signal))
    if len(pair) <= VAR_ORDER:
        return None
    target_data = pair[VAR_ORDER:]
    design = np.column_stack([
        np.ones(len(target_data)),
        *[
            pair[VAR_ORDER - lag:-lag, component]
            for lag in range(1, VAR_ORDER + 1)
            for component in (0, 1)
        ]
    ])
    try:
        coefficients = np.linalg.lstsq(design, target_data, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    residuals = target_data - design @ coefficients
    full_source = float(np.mean(residuals[:, 0] ** 2))
    full_target = float(np.mean(residuals[:, 1] ** 2))
    restricted_source = restricted[source]
    restricted_target = restricted[target]
    variances = (full_source, full_target, restricted_source, restricted_target)
    if any(value is None or not np.isfinite(value) or value <= 0
           for value in variances):
        return None
    forward = np.log(restricted_target / full_target)
    backward = np.log(restricted_source / full_source)
    denominator = forward + backward
    if denominator <= 0:
        return None
    return (f"{source}-{target}", float((forward - backward) / denominator))


def _gc_dai(data, channel_index, progress_callback=None):
    _report_progress(progress_callback, "Calculating GC-DAI residual models")
    restricted = {
        electrode: _ar_residual_variance(data[index])
        for electrode, index in channel_index.items()
    }
    pairs = [
        (source, target) for source, target in GC_PAIRS
        if source in channel_index and target in channel_index
    ]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as executor:
        values = executor.map(
            lambda pair: _gc_dai_pair(
                data, channel_index, restricted, pair[0], pair[1]
            ),
            pairs,
        )
        results = []
        for index, item in enumerate(values, start=1):
            if item is not None:
                results.append(item)
            if (
                index == 1
                or index % 10 == 0
                or index == len(pairs)
            ):
                _report_progress(
                    progress_callback,
                    f"Calculating GC-DAI pairs {index} of {len(pairs)}",
                )
        return dict(results)


def _aperiodic(data, sfreq, channel_index, progress_callback=None):
    from fooof import FOOOF
    from scipy.signal import welch

    n_fft = 1024
    noverlap = 512
    freqs, psds = welch(
        data, fs=sfreq, nperseg=n_fft, noverlap=noverlap, axis=1
    )
    mask = (freqs >= 1) & (freqs <= 40)
    freqs = freqs[mask]
    psds = psds[:, mask]
    if not len(freqs):
        raise ValueError("recording has no power spectral bins in 1-40 Hz")
    target_freqs = np.arange(1, 40.000001, 0.5)
    result = {}
    channel_names = list(channel_index)
    for index, name in enumerate(channel_names):
        _report_progress(
            progress_callback,
            f"Calculating Aperiodic metrics (channel {index + 1} of {len(channel_names)})",
        )
        interpolated = np.interp(target_freqs, freqs, psds[index]) * 1e12
        model = FOOOF(
            peak_width_limits=[1, 8],
            max_n_peaks=6,
            min_peak_height=0.1,
            verbose=False
        )
        model.fit(target_freqs, interpolated, [3, 40])
        slope = model.get_params("aperiodic_params", "exponent")
        if np.isfinite(slope):
            result[name] = float(slope)
    return result


def _process_recording(edf_path, progress_callback=None):
    _report_progress(progress_callback, "Loading and filtering EDF signals")
    data, sfreq, channel_names = _load_preprocessed(edf_path)
    channel_index = {name: index for index, name in enumerate(channel_names)}
    _report_progress(progress_callback, "Calculating PLV")
    plv = _plv_bands(data, sfreq, channel_index, progress_callback)
    gc_dai = _gc_dai(data, channel_index, progress_callback)
    aperiodic = _aperiodic(data, sfreq, channel_index, progress_callback)
    metrics = {
        "Coherence": {band: {} for band in FREQUENCY_BANDS},
        "DAI": {band: {} for band in FREQUENCY_BANDS},
        "PLV": plv,
        "GC-DAI": {"Broadband": gc_dai},
        "Aperiodic": {"Broadband": aperiodic},
    }
    pairs = [
        (source, target) for source, target in PAIRS
        if source in channel_index and target in channel_index
    ]
    for index, (source, target) in enumerate(pairs, start=1):
        i, j = channel_index[source], channel_index[target]
        pair = f"{source}-{target}"
        _report_progress(
            progress_callback,
            f"Calculating Coherence (pair {index} of {len(pairs)})",
        )
        coh = _coherence_bands(data[i], data[j], sfreq)
        _report_progress(
            progress_callback,
            f"Calculating DAI (pair {index} of {len(pairs)})",
        )
        dai = _dai_bands(data[i], data[j], sfreq)
        for band in FREQUENCY_BANDS:
            if coh[band] is not None:
                metrics["Coherence"][band][pair] = coh[band]
            if dai[band] is not None:
                metrics["DAI"][band][pair] = dai[band]
    return metrics


def compute_subject_metrics(edf_paths, progress_callback=None):
    """Calculate all supported metrics and average valid features across EDFs."""
    paths = list(edf_paths)
    if not paths:
        raise ValueError("At least one EDF recording is required.")

    recordings = []
    for index, path in enumerate(paths, start=1):
        if os.path.splitext(path)[1].casefold() != ".edf":
            raise ValueError(f"{os.path.basename(path)} is not an EDF file.")
        file_progress = lambda message: _report_progress(
            progress_callback,
            f"Processing file {index} of {len(paths)}: {message}",
        )
        try:
            recordings.append(_process_recording(path, file_progress))
        except Exception as exc:
            raise ValueError(
                f"Could not process {os.path.basename(path)}: {exc}"
            ) from exc
        file_progress("Complete")

    _report_progress(
        progress_callback,
        f"Averaging metrics across {len(recordings)} recordings",
    )
    averaged = {}
    for metric in recordings[0]:
        averaged[metric] = {}
        for band in recordings[0][metric]:
            features = set().union(
                *(
                    set(recording.get(metric, {}).get(band, {}))
                    for recording in recordings
                )
            )
            averaged[metric][band] = {}
            for feature in features:
                value = _finite_mean(
                    recording.get(metric, {}).get(band, {}).get(feature)
                    for recording in recordings
                )
                if value is not None:
                    averaged[metric][band][feature] = value
    _report_progress(progress_callback, "Metric averaging complete")
    return averaged
