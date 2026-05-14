"""
Plotting utilities for the EEG pipeline.

Kept in a separate module so the core pipeline has no hard dependency
on matplotlib — useful when running on headless servers or in batch jobs.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram as _compute_spectrogram

from .pipeline import fft_amplitude_spectrum


def _timeblock_labels(n_timeblocks: int) -> list[str]:
    """
    Return human-readable labels for ``n_timeblocks`` chronological chunks.

    Special cases the common Pre/Post (n=2) and Early/Mid/Late (n=3) cases;
    falls back to "Block 1", "Block 2", … for larger values.
    """
    if n_timeblocks == 1:
        return ["All trials"]
    if n_timeblocks == 2:
        return ["Pre", "Post"]
    if n_timeblocks == 3:
        return ["Early", "Mid", "Late"]
    return [f"Block {i + 1}" for i in range(n_timeblocks)]


def plot_grand_average(
    all_results: dict[str, np.ndarray],
    fs: float,
    sweep_bins: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    tag_freqs: tuple[float, ...] = (6.0, 7.5),
    fmax: float = 17.0,
    figsize: tuple[float, float] = (14, 18),
    dpi: int = 200,
    title: str | None = None,

    timeblock_labels: list[str] | None = None,
    cmap: str = "viridis",
    colors: list | None = None,
#     timeblock_labels: list[str] | None = None,
#     cmap: str = "tab10",
):
    """
    Plot the grand-average time series and FFT spectrum for each sweep bin.

    Accepts either timeblock-resolved or aggregate per-condition data.
    For each requested bin, two panels are drawn side-by-side:

    * **Left**: amplitude spectrum, with vertical bands at each tagging
      frequency and its second harmonic for visual reference.
    * **Right**: time-domain grand average across all conditions.

    When the input has a leading timeblock axis (3-D arrays of shape
    ``(n_timeblocks, n_bins, bin_samples)``), each timeblock is plotted
    as a separate trace using a sequential colormap so the temporal
    progression across the session is visually obvious. When the input
    is 2-D ``(n_bins, bin_samples)``, a single trace per bin is drawn.

    Both panels show ±1 standard error of the mean across conditions as
    a shaded band. NaN-aware reductions are used throughout so artifact-
    rejected samples don't pull the mean toward zero.

    Parameters
    ----------
    all_results : dict[str, np.ndarray]
        Maps a condition/subject key to either:

        * a 2-D array ``(n_bins, bin_samples)`` — single trace per bin, or
        * a 3-D array ``(n_timeblocks, n_bins, bin_samples)`` — one trace
          per timeblock per bin.

        All values in the dict must have the same shape.
    fs : float
        Sampling rate in Hz.
    sweep_bins : tuple of int
        Indices (0-based) of the bins to plot. Defaults to bins 1-6,
        skipping the prelude at index 0.
    tag_freqs : tuple of float, default (6.0, 7.5)
        Stimulus tagging frequencies; second harmonics are also marked.
    fmax : float, default 17.0
        Upper x-limit for the spectrum panels.
    figsize, dpi : matplotlib figure parameters.
    title : str, optional
        Optional super-title.
    timeblock_labels : list of str, optional
        Labels for each timeblock in the legend. If ``None``, sensible
        defaults are used: ``["Pre", "Post"]`` for 2 blocks,
        ``["Early", "Mid", "Late"]`` for 3, and ``["Block 1", ...]`` for
        more.
    cmap : str, default "viridis"
        Matplotlib colormap name used to color timeblock traces.

    Returns
    -------
    matplotlib.figure.Figure
        The figure object, for further customization or saving.
    """
    keys = list(all_results.keys())
    if not keys:
        raise ValueError("all_results is empty")

    # Stack across conditions
    stacked = np.stack([all_results[k] for k in keys], axis=0)
    n_conditions = stacked.shape[0]

    # Detect whether the caller passed timeblock-resolved data:
    #   2-D values → stacked.ndim == 3 (n_cond, n_bins, n_samp)
    #   3-D values → stacked.ndim == 4 (n_cond, n_timeblocks, n_bins, n_samp)
    if stacked.ndim == 3:
        has_timeblocks = False
        n_timeblocks = 1
        # Insert a length-1 timeblock axis so the plotting code below is uniform.
        stacked = stacked[:, np.newaxis]
    elif stacked.ndim == 4:
        has_timeblocks = True
        n_timeblocks = stacked.shape[1]
    else:
        raise ValueError(
            f"Each value in all_results must be 2-D (n_bins, bin_samples) "
            f"or 3-D (n_timeblocks, n_bins, bin_samples). Got ndim={stacked.ndim - 1}."
        )

    # Now stacked is always (n_conditions, n_timeblocks, n_bins, bin_samples)
    bin_samples = stacked.shape[3]

    # Grand average and SEM across conditions (axis 0)
    grand_mean = np.nanmean(stacked, axis=0)
    grand_sem = np.nanstd(stacked, axis=0) / np.sqrt(n_conditions)

    # FFT each (condition, timeblock, bin) trace, then average over conditions
    freqs, spectra = fft_amplitude_spectrum(stacked, fs)
    fft_mean = np.nanmean(spectra, axis=0)
    fft_sem = np.nanstd(spectra, axis=0) / np.sqrt(n_conditions)

    time_axis = np.arange(bin_samples) / fs

    # Resolve labels and colors for the timeblock traces
    labels = timeblock_labels or _timeblock_labels(n_timeblocks)
    if len(labels) != n_timeblocks:
        raise ValueError(
            f"timeblock_labels has length {len(labels)} but data has "
            f"{n_timeblocks} timeblocks"
        )
    
    if colors is not None:
        if len(colors) != n_timeblocks:
            raise ValueError(
                f"colors has length {len(colors)} but data has {n_timeblocks} timeblocks"
            )
        block_colors = list(colors)
    elif n_timeblocks == 1:
        block_colors = ["#222222"]
    else:
        colormap = plt.get_cmap(cmap)
        block_colors = [colormap(i / (n_timeblocks - 1)) for i in range(n_timeblocks)]

    # colormap = plt.get_cmap(cmap)
    # if n_timeblocks == 1:
    #     block_colors = ["#222222"]
    # else:
    #     block_colors = [colormap(i / (n_timeblocks - 1)) for i in range(n_timeblocks)]

    n_rows = len(sweep_bins)
    fig, axes = plt.subplots(n_rows, 2, figsize=figsize, dpi=dpi, squeeze=False)

    if title is None:
        suffix = f", {n_timeblocks} timeblocks" if has_timeblocks else ""
        title = f"Grand average — {n_conditions} conditions{suffix}"
    fig.suptitle(title, fontsize=13)

    tag_colors = {6.0: "#8ce784", 7.5: "#ad96e2"}

    for row, b in enumerate(sweep_bins):
        ax_fft, ax_ts = axes[row, 0], axes[row, 1]

        # ---- One trace per timeblock ------------------------------------
        for tb in range(n_timeblocks):
            color = block_colors[tb]
            label = labels[tb] if row == 0 else None

            # Spectrum
            ax_fft.plot(freqs, fft_mean[tb, b], color=color,
                        linewidth=0.9, alpha=0.9, label=label)
            ax_fft.fill_between(
                freqs,
                fft_mean[tb, b] - fft_sem[tb, b],
                fft_mean[tb, b] + fft_sem[tb, b],
                alpha=0.18, color=color,
            )

            # Time series
            ax_ts.plot(time_axis, grand_mean[tb, b], color=color,
                       linewidth=0.9, alpha=0.9, label=label)
            ax_ts.fill_between(
                time_axis,
                grand_mean[tb, b] - grand_sem[tb, b],
                grand_mean[tb, b] + grand_sem[tb, b],
                alpha=0.18, color=color,
            )

        # ---- Tag-frequency markers on spectrum --------------------------
        for f0 in tag_freqs:
            tcolor = tag_colors.get(f0, "#888")
            for h, lw in [(1, 6), (2, 4)]:
                ax_fft.axvline(f0 * h, color=tcolor, linewidth=lw, alpha=0.18,
                               label=(f"{f0} Hz" if (h == 1 and row == 0) else None))
        ax_fft.set_xlim(4, fmax)
        ax_fft.set_ylim(bottom=0)
        ax_fft.set_ylabel(f"Bin {b + 1}\nAmplitude (µV)", fontsize=8)
        if row == 0:
            ax_fft.set_title("FFT spectrum", fontsize=11)
            ax_fft.legend(fontsize=7, loc="upper right")
        if row == n_rows - 1:
            ax_fft.set_xlabel("Frequency (Hz)")

        # ---- Time series cosmetics --------------------------------------
        ax_ts.axhline(0, color="k", linewidth=0.5, linestyle="--")
        ax_ts.set_xlim(time_axis[0], time_axis[-1])
        ax_ts.set_ylabel("Amplitude (µV)", fontsize=8)
        if row == 0:
            ax_ts.set_title("Time series", fontsize=11)
            if n_timeblocks > 1:
                ax_ts.legend(fontsize=7, loc="upper right")
        if row == n_rows - 1:
            ax_ts.set_xlabel("Time (s)")

    fig.tight_layout()
    return fig


def plot_contrast_response(
    all_results: dict[str, np.ndarray],
    fs: float,
    sweep_bins: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    tag_freqs: tuple[float, ...] = (6.0, 7.5),
    colors: list | None = None,
    timeblock_labels: list[str] | None = None,
    fmin: float = 4.0,
    fmax: float = 9.0,
    figsize: tuple[float, float] = (8, 14),
    dpi: int = 200,
    title: str | None = None,
) -> "plt.Figure":
    """
    Three-panel contrast response figure for frequency-tagged EEG data.

    Parameters
    ----------
    all_results : dict[str, np.ndarray]
        Maps a session key to a 3-D array of shape
        ``(n_timeblocks, n_bins, bin_samples)`` — occipital-channel average
        already split into timeblocks (output of the main pipeline).
    fs : float
        Sampling rate in Hz.
    sweep_bins : tuple of int
        0-based indices of the core sweep bins to include (prelude and
        postlude are excluded here).
    tag_freqs : tuple of float
        Stimulus tagging frequencies in Hz.
    colors : list, optional
        One colour per timeblock. Defaults to viridis.
    timeblock_labels : list of str, optional
        Legend labels per timeblock (e.g. ``["Pre", "Post"]``).
    fmin, fmax : float
        Frequency range for the spectrum panel (Hz).
    figsize, dpi : matplotlib figure parameters.
    title : str, optional
        Figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure

    Panel layout
    ------------
    Row 1 — Average FFT spectrum (fmin–fmax Hz), Pre/Post overlaid.
    Row 2 — Contrast response function: amplitude at each tag frequency
             per sweep bin, Pre/Post overlaid with solid/dashed lines.
    Row 3 — Grand-average time series with vertical lines at bin
             boundaries, Pre/Post overlaid.
    """
    keys = list(all_results.keys())
    if not keys:
        raise ValueError("all_results is empty")

    stacked = np.stack([all_results[k] for k in keys], axis=0)

    if stacked.ndim == 3:
        stacked = stacked[:, np.newaxis]

    n_subjects, n_timeblocks, _, bin_samples = stacked.shape

    sweep_data = stacked[:, :, list(sweep_bins), :]
    n_sweep_bins = len(sweep_bins)

    # ---- FFT (shared between rows 1 and 2) ------------------------------
    freqs, spectra = fft_amplitude_spectrum(sweep_data, fs)
    # spectra: (n_subjects, n_timeblocks, n_sweep_bins, n_freq)

    # Row 1: average over bins per subject, then mean/SEM across subjects
    spec_per_subject = np.nanmean(spectra, axis=2)          # (n_subj, n_tb, n_freq)
    spec_mean = np.nanmean(spec_per_subject, axis=0)        # (n_tb, n_freq)
    spec_sem  = np.nanstd(spec_per_subject, axis=0) / np.sqrt(n_subjects)
    freq_mask = (freqs >= fmin) & (freqs <= fmax)

    # Row 2: amplitude at each tag frequency, per sweep bin
    crf_data: dict[float, dict] = {}
    for f_tag in tag_freqs:
        idx = int(np.argmin(np.abs(freqs - f_tag)))
        amp = spectra[:, :, :, idx]                          # (n_subj, n_tb, n_bins)
        crf_data[f_tag] = {
            "mean": np.nanmean(amp, axis=0),                 # (n_tb, n_bins)
            "sem":  np.nanstd(amp,  axis=0) / np.sqrt(n_subjects),
        }

    # Row 3: concatenate bins along time axis
    ts = sweep_data.reshape(n_subjects, n_timeblocks, n_sweep_bins * bin_samples)
    ts_mean = np.nanmean(ts, axis=0)                        # (n_tb, total_samples)
    ts_sem  = np.nanstd(ts,  axis=0) / np.sqrt(n_subjects)
    time_axis = np.arange(n_sweep_bins * bin_samples) / fs
    bin_boundaries = [b * bin_samples / fs for b in range(1, n_sweep_bins)]

    # ---- Colors and labels ----------------------------------------------
    labels = timeblock_labels or _timeblock_labels(n_timeblocks)
    if len(labels) != n_timeblocks:
        raise ValueError(
            f"timeblock_labels has {len(labels)} entries but data has "
            f"{n_timeblocks} timeblocks"
        )
    if colors is not None:
        if len(colors) != n_timeblocks:
            raise ValueError(
                f"colors has {len(colors)} entries but data has {n_timeblocks} timeblocks"
            )
        block_colors = list(colors)
    elif n_timeblocks == 1:
        block_colors = ["#222222"]
    else:
        colormap = plt.get_cmap("viridis")
        block_colors = [colormap(i / (n_timeblocks - 1)) for i in range(n_timeblocks)]

    tag_linestyles = {tag_freqs[0]: "-", tag_freqs[1]: "--"}
    tag_band_colors = {6.0: "#8ce784", 7.5: "#ad96e2"}

    # 1-based bin numbers for axis labels, matching plot_grand_average convention
    bin_labels = [b + 1 for b in sweep_bins]

    # ---- Figure ---------------------------------------------------------
    fig, (ax_spec, ax_crf, ax_ts) = plt.subplots(3, 1, figsize=figsize, dpi=dpi)

    if title:
        fig.suptitle(title, fontsize=13)

    # ---- Row 1: FFT Spectrum --------------------------------------------
    for tb in range(n_timeblocks):
        c = block_colors[tb]
        ax_spec.plot(
            freqs[freq_mask], spec_mean[tb, freq_mask],
            color=c, linewidth=1.2, label=labels[tb],
        )
        ax_spec.fill_between(
            freqs[freq_mask],
            (spec_mean - spec_sem)[tb, freq_mask],
            (spec_mean + spec_sem)[tb, freq_mask],
            alpha=0.18, color=c,
        )
    for f_tag in tag_freqs:
        ax_spec.axvline(
            f_tag,
            color=tag_band_colors.get(f_tag, "#888"),
            linewidth=5, alpha=0.2, label=f"{f_tag} Hz",
        )
    ax_spec.set_xlim(fmin, fmax)
    ax_spec.set_ylim(bottom=0)
    ax_spec.set_xlabel("Frequency (Hz)")
    ax_spec.set_ylabel("Amplitude (µV)")
    ax_spec.set_title("FFT Spectrum")
    ax_spec.legend(fontsize=8, loc="upper right")

    # ---- Row 2: Contrast Response Function ------------------------------
    x = np.array(bin_labels)
    for tb in range(n_timeblocks):
        c = block_colors[tb]
        for f_tag in tag_freqs:
            mean = crf_data[f_tag]["mean"][tb]
            sem  = crf_data[f_tag]["sem"][tb]
            ax_crf.plot(
                x, mean,
                color=c, linestyle=tag_linestyles[f_tag],
                linewidth=1.2, marker="o", markersize=4,
                label=f"{labels[tb]} {f_tag} Hz",
            )
            ax_crf.fill_between(x, mean - sem, mean + sem, alpha=0.15, color=c)
    ax_crf.set_xlabel("Bin")
    ax_crf.set_ylabel("Amplitude (µV)")
    ax_crf.set_title("Contrast Response Function")
    ax_crf.set_xticks(x)
    ax_crf.legend(fontsize=8, loc="upper right")

    # ---- Row 3: Time Series ---------------------------------------------
    for tb in range(n_timeblocks):
        c = block_colors[tb]
        ax_ts.plot(time_axis, ts_mean[tb], color=c, linewidth=1.0, label=labels[tb])
        ax_ts.fill_between(
            time_axis,
            ts_mean[tb] - ts_sem[tb],
            ts_mean[tb] + ts_sem[tb],
            alpha=0.18, color=c,
        )
    for t_bound in bin_boundaries:
        ax_ts.axvline(t_bound, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    # Bin number labels centred in each segment along the top edge
    for i, b_label in enumerate(bin_labels):
        t_center = (i + 0.5) * bin_samples / fs
        ax_ts.text(
            t_center, 1.0, f"Bin {b_label}",
            ha="center", va="bottom", fontsize=7, color="gray",
            transform=ax_ts.get_xaxis_transform(),
        )
    ax_ts.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax_ts.set_xlim(time_axis[0], time_axis[-1])
    ax_ts.set_xlabel("Time (s)")
    ax_ts.set_ylabel("Amplitude (µV)")
    ax_ts.set_title("Time Series")
    ax_ts.legend(fontsize=8, loc="upper right")

    #fig.tight_layout()
    return fig


def plot_spectrogram(
    all_results: dict[str, np.ndarray],
    fs: float,
    sweep_bins: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    tag_freqs: tuple[float, ...] = (6.0, 7.5),
    fmin: float = 4.0,
    fmax: float = 9.0,
    nperseg: int | None = None,
    nfft: int | None = None,
    timeblock_labels: list[str] | None = None,
    cmap: str = "inferno",
    figsize: tuple[float, float] = (12, 8),
    dpi: int = 200,
    title: str | None = None,
) -> "plt.Figure":
    """
    Grand-average time-frequency spectrogram across a full sweep trial.

    All sweep bins are concatenated into one continuous trial per subject.
    Spectrograms are computed per subject and averaged in the power domain
    before dB conversion. The result is two panels (one per timeblock, e.g.
    Pre and Post) stacked vertically, each showing how power at each
    frequency evolves across the trial.

    Parameters
    ----------
    all_results : dict[str, np.ndarray]
        Maps a session key to ``(n_timeblocks, n_bins, bin_samples)``.
    fs : float
        Sampling rate in Hz.
    sweep_bins : tuple of int
        0-based indices of the core sweep bins to include.
    tag_freqs : tuple of float
        Stimulus tagging frequencies; marked as horizontal dotted lines.
    fmin, fmax : float
        Frequency range to display (Hz).
    nperseg : int, optional
        STFT window length in samples. Larger values give finer frequency
        resolution at the cost of time resolution. Defaults to ``int(fs)``,
        which gives 1 Hz frequency resolution.
    nfft : int, optional
        FFT length for zero-padding. Must be >= nperseg. Zero-padding does
        not improve frequency resolution but produces a smoother-looking
        frequency axis by interpolating between true spectral estimates.
        Defaults to ``nperseg * 8``.
    timeblock_labels : list of str, optional
        Row labels (e.g. ``["Pre", "Post"]``).
    cmap : str, default ``"inferno"``
        Matplotlib colormap for the spectrogram panels.
    figsize, dpi : matplotlib figure parameters.
    title : str, optional
        Figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure
        n_timeblocks rows × 1 column, shared colorbar.
    """
    keys = list(all_results.keys())
    if not keys:
        raise ValueError("all_results is empty")

    stacked = np.stack([all_results[k] for k in keys], axis=0)
    if stacked.ndim == 3:
        stacked = stacked[:, np.newaxis]

    n_subjects, n_timeblocks, _, bin_samples = stacked.shape
    n_sweep = len(sweep_bins)
    trial_samples = n_sweep * bin_samples

    # Concatenate all sweep bins into one continuous trial per subject
    sweep_data = stacked[:, :, list(sweep_bins), :]
    # (n_subjects, n_timeblocks, n_sweep, bin_samples)
    trial_data = sweep_data.reshape(n_subjects, n_timeblocks, trial_samples)
    # (n_subjects, n_timeblocks, trial_samples)

    if nperseg is None:
        nperseg = min(int(fs), trial_samples // 2)
    if nfft is None:
        nfft = nperseg * 8

    # ---- Compute spectrograms per subject -------------------------------
    _f, t_axis, _ = _compute_spectrogram(
        trial_data[0, 0], fs, nperseg=nperseg, nfft=nfft
    )
    freq_mask  = (_f >= fmin) & (_f <= fmax)
    f_plot     = _f[freq_mask]
    n_freq_out = int(freq_mask.sum())
    n_time_out = len(t_axis)

    all_specs = np.empty((n_subjects, n_timeblocks, n_freq_out, n_time_out))
    for s in range(n_subjects):
        for tb in range(n_timeblocks):
            signal = np.nan_to_num(trial_data[s, tb], nan=0.0)
            _, _, Sxx = _compute_spectrogram(signal, fs, nperseg=nperseg, nfft=nfft)
            all_specs[s, tb] = Sxx[freq_mask]

    # Average in power domain across subjects, then convert to dB
    mean_specs = np.nanmean(all_specs, axis=0)    # (n_tb, n_freq, n_time)
    specs_db   = 10.0 * np.log10(mean_specs + 1e-12)

    # Shared colorscale (5th–95th percentile for robustness against outliers)
    vmin = float(np.nanpercentile(specs_db, 5))
    vmax = float(np.nanpercentile(specs_db, 95))

    # ---- Labels ---------------------------------------------------------
    labels = timeblock_labels or _timeblock_labels(n_timeblocks)
    bin_boundaries = [b * bin_samples / fs for b in range(1, n_sweep)]

    # ---- Figure ---------------------------------------------------------
    fig, axes = plt.subplots(
        n_timeblocks, 1, figsize=figsize, dpi=dpi, squeeze=False
    )
    if title:
        fig.suptitle(title, fontsize=13)

    for tb in range(n_timeblocks):
        ax = axes[tb, 0]

        ax.pcolormesh(
            t_axis, f_plot, specs_db[tb],
            vmin=vmin, vmax=vmax, cmap=cmap, shading="gouraud",
        )

        # Bin boundary markers
        for t_bound in bin_boundaries:
            ax.axvline(t_bound, color="white", linewidth=0.8, linestyle="--", alpha=0.5)

        # Bin number labels along the top edge


        # Tag frequency markers
        for f_tag in tag_freqs:
            if fmin <= f_tag <= fmax:
                ax.axhline(
                    f_tag, color="white",
                    linewidth=0.7, linestyle=":", alpha=0.6,
                )

        ax.set_xlim(t_axis[0], t_axis[-1])
        ax.set_ylim(fmin, fmax)
        ax.set_ylabel(f"{labels[tb]}\nFrequency (Hz)", fontsize=9)
        if tb == n_timeblocks - 1:
            ax.set_xlabel("Time (s)")

    # Shared colorbar
    fig.colorbar(
        plt.cm.ScalarMappable(
            norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap
        ),
        ax=axes.ravel().tolist(),
        location="right",
        label="Power (dB)",
        fraction=0.02,
        pad=0.04,
    )

    #fig.tight_layout()
    return fig


def plot_spectrogram_trials(
    binned_trials: dict[str, np.ndarray],
    fs: float,
    n_timeblocks: int = 2,
    sweep_bins: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    tag_freqs: tuple[float, ...] = (6.0, 7.5),
    fmin: float = 4.0,
    fmax: float = 9.0,
    nperseg: int | None = None,
    nfft: int | None = None,
    timeblock_labels: list[str] | None = None,
    cmap: str = "inferno",
    figsize: tuple[float, float] = (12, 8),
    dpi: int = 200,
    title: str | None = None,
) -> "plt.Figure":
    """
    Trial-by-trial spectrogram averaged first across trials, then across subjects.

    Unlike ``plot_spectrogram`` (which computes the spectrogram of the
    trial-averaged signal and therefore only captures the phase-locked
    SSVEP component), this function computes the spectrogram for every
    individual trial, averages those power spectra within each timeblock,
    and then averages across subjects. The result reflects total power —
    both the SSVEP signal and background EEG — and is the standard approach
    for time-frequency representations in EEG research.

    Parameters
    ----------
    binned_trials : dict[str, np.ndarray]
        Maps a session key to an array of shape
        ``(n_trials, n_bins, bin_samples)`` — occipital-channel average,
        trials intact (not yet averaged across trials).
    fs : float
        Sampling rate in Hz.
    n_timeblocks : int, default 2
        Number of chronological trial splits (e.g. 2 = Pre / Post).
    sweep_bins : tuple of int
        0-based indices of the core sweep bins.
    tag_freqs : tuple of float
        Tagging frequencies; marked as horizontal dotted lines.
    fmin, fmax : float
        Frequency range to display (Hz).
    nperseg : int, optional
        STFT window length. Defaults to ``min(int(fs), trial_samples // 2)``.
    nfft : int, optional
        FFT length for zero-padding (smoother frequency axis).
        Defaults to ``nperseg * 8``.
    timeblock_labels : list of str, optional
        Row labels. Defaults to ``["Pre", "Post"]`` for 2 timeblocks.
    cmap : str, default ``"inferno"``
    figsize, dpi : matplotlib figure parameters.
    title : str, optional

    Returns
    -------
    matplotlib.figure.Figure
        n_timeblocks rows × 1 column, shared colorbar.
    """
    keys = list(binned_trials.keys())
    if not keys:
        raise ValueError("binned_trials is empty")

    sample        = next(iter(binned_trials.values()))
    _, _, bin_samples = sample.shape
    n_sweep       = len(sweep_bins)
    trial_samples = n_sweep * bin_samples

    if nperseg is None:
        nperseg = min(int(fs), trial_samples // 2)
    if nfft is None:
        nfft = nperseg * 8

    # Resolve spectrogram output shape from a dummy signal
    _f, t_axis, _ = _compute_spectrogram(
        np.zeros(trial_samples), fs, nperseg=nperseg, nfft=nfft
    )
    freq_mask  = (_f >= fmin) & (_f <= fmax)
    f_plot     = _f[freq_mask]
    n_freq_out = int(freq_mask.sum())
    n_time_out = len(t_axis)

    # ---- Per-subject: spectrogram per trial → average within timeblock --
    subject_specs = []  # each entry: (n_timeblocks, n_freq_out, n_time_out)

    for key in keys:
        data     = binned_trials[key]                         # (n_trials, n_bins, bin_samples)
        n_trials = data.shape[0]

        # Concatenate sweep bins along time axis for each trial
        sweep  = data[:, list(sweep_bins), :]                 # (n_trials, n_sweep, bin_samples)
        trials = sweep.reshape(n_trials, trial_samples)       # (n_trials, trial_samples)

        # Split trials chronologically into timeblocks
        tb_indices = np.array_split(np.arange(n_trials), n_timeblocks)

        tb_specs = np.empty((n_timeblocks, n_freq_out, n_time_out))
        for tb, idx in enumerate(tb_indices):
            trial_specs = []
            for t in idx:
                signal = np.nan_to_num(trials[t], nan=0.0)
                _, _, Sxx = _compute_spectrogram(signal, fs, nperseg=nperseg, nfft=nfft)
                trial_specs.append(Sxx[freq_mask])
            tb_specs[tb] = np.mean(trial_specs, axis=0)

        subject_specs.append(tb_specs)

    # Average in power domain across subjects, then convert to dB
    all_specs  = np.stack(subject_specs, axis=0)          # (n_subj, n_tb, n_freq, n_time)
    mean_specs = np.nanmean(all_specs, axis=0)            # (n_tb, n_freq, n_time)
    specs_db   = 10.0 * np.log10(mean_specs + 1e-12)

    vmin = float(np.nanpercentile(specs_db, 5))
    vmax = float(np.nanpercentile(specs_db, 95))

    # ---- Labels ---------------------------------------------------------
    labels         = timeblock_labels or _timeblock_labels(n_timeblocks)
    bin_boundaries = [b * bin_samples / fs for b in range(1, n_sweep)]

    # ---- Figure ---------------------------------------------------------
    fig, axes = plt.subplots(
        n_timeblocks, 1, figsize=figsize, dpi=dpi, squeeze=False
    )
    if title:
        fig.suptitle(title, fontsize=13)

    for tb in range(n_timeblocks):
        ax = axes[tb, 0]

        ax.pcolormesh(
            t_axis, f_plot, specs_db[tb],
            vmin=vmin, vmax=vmax, cmap=cmap, shading="gouraud",
        )
        for t_bound in bin_boundaries:
            ax.axvline(t_bound, color="white", linewidth=0.8, linestyle="--", alpha=0.5)

        for f_tag in tag_freqs:
            if fmin <= f_tag <= fmax:
                ax.axhline(f_tag, color="white", linewidth=0.7, linestyle=":", alpha=0.6)

        ax.set_xlim(t_axis[0], t_axis[-1])
        ax.set_ylim(fmin, fmax)
        ax.set_ylabel(f"{labels[tb]}\nFrequency (Hz)", fontsize=9)
        if tb == n_timeblocks - 1:
            ax.set_xlabel("Time (s)")

    fig.colorbar(
        plt.cm.ScalarMappable(
            norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap
        ),
        ax=axes.ravel().tolist(),
        location="right",
        label="Power (dB)",
        fraction=0.02,
        pad=0.04,
    )

    #fig.tight_layout()
    return fig


def plot_spectrogram_diff(
    binned_trials: dict[str, np.ndarray],
    fs: float,
    sweep_bins: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    tag_freqs: tuple[float, ...] = (6.0, 7.5),
    fmin: float = 4.0,
    fmax: float = 9.0,
    nperseg: int | None = None,
    nfft: int | None = None,
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (12, 4),
    dpi: int = 200,
    title: str | None = None,
) -> "plt.Figure":
    """
    Post minus Pre difference spectrogram, averaged across subjects.

    Uses the same trial-by-trial averaging as ``plot_spectrogram_trials``
    but subtracts the Pre spectrogram from the Post spectrogram (in dB).
    Positive values (warm colours) indicate power increases from Pre to
    Post; negative values (cool colours) indicate decreases.

    Parameters
    ----------
    binned_trials : dict[str, np.ndarray]
        Maps a session key to ``(n_trials, n_bins, bin_samples)``.
    fs : float
        Sampling rate in Hz.
    sweep_bins : tuple of int
        0-based indices of the core sweep bins.
    tag_freqs : tuple of float
        Tagging frequencies; marked as horizontal dotted lines.
    fmin, fmax : float
        Frequency range to display (Hz).
    nperseg : int, optional
        STFT window length. Defaults to ``min(int(fs), trial_samples // 2)``.
    nfft : int, optional
        FFT length for zero-padding. Defaults to ``nperseg * 8``.
    cmap : str, default ``"RdBu_r"``
        Diverging colormap. Warm = power increase, cool = power decrease.
    figsize, dpi : matplotlib figure parameters.
    title : str, optional

    Returns
    -------
    matplotlib.figure.Figure
        Single panel showing Post − Pre power difference in dB.
    """
    keys = list(binned_trials.keys())
    if not keys:
        raise ValueError("binned_trials is empty")

    sample            = next(iter(binned_trials.values()))
    _, _, bin_samples = sample.shape
    n_sweep           = len(sweep_bins)
    trial_samples     = n_sweep * bin_samples

    if nperseg is None:
        nperseg = min(int(fs), trial_samples // 2)
    if nfft is None:
        nfft = nperseg * 8

    _f, t_axis, _ = _compute_spectrogram(
        np.zeros(trial_samples), fs, nperseg=nperseg, nfft=nfft
    )
    freq_mask  = (_f >= fmin) & (_f <= fmax)
    f_plot     = _f[freq_mask]
    n_freq_out = int(freq_mask.sum())
    n_time_out = len(t_axis)

    # ---- Per-subject: spectrogram per trial → average within Pre / Post --
    subject_specs = []  # each: (2, n_freq, n_time)

    for key in keys:
        data     = binned_trials[key]
        n_trials = data.shape[0]

        sweep  = data[:, list(sweep_bins), :]
        trials = sweep.reshape(n_trials, trial_samples)

        pre_idx, post_idx = np.array_split(np.arange(n_trials), 2)

        tb_specs = np.empty((2, n_freq_out, n_time_out))
        for tb, idx in enumerate([pre_idx, post_idx]):
            trial_specs = []
            for t in idx:
                signal = np.nan_to_num(trials[t], nan=0.0)
                _, _, Sxx = _compute_spectrogram(signal, fs, nperseg=nperseg, nfft=nfft)
                trial_specs.append(Sxx[freq_mask])
            tb_specs[tb] = np.mean(trial_specs, axis=0)

        subject_specs.append(tb_specs)

    # Average across subjects in power domain, convert to dB, then difference
    all_specs  = np.stack(subject_specs, axis=0)        # (n_subj, 2, n_freq, n_time)
    mean_specs = np.nanmean(all_specs, axis=0)          # (2, n_freq, n_time)
    specs_db   = 10.0 * np.log10(mean_specs + 1e-12)
    diff_db    = specs_db[1] - specs_db[0]              # Post − Pre

    # Symmetric colorscale centred at zero
    max_abs    = float(np.nanpercentile(np.abs(diff_db), 95))
    vmin, vmax = -max_abs, max_abs

    bin_boundaries = [b * bin_samples / fs for b in range(1, n_sweep)]

    # ---- Figure ---------------------------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    if title:
        fig.suptitle(title, fontsize=13)

    ax.pcolormesh(
        t_axis, f_plot, diff_db,
        vmin=vmin, vmax=vmax, cmap=cmap, shading="gouraud",
    )
    for t_bound in bin_boundaries:
        ax.axvline(t_bound, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
    for f_tag in tag_freqs:
        if fmin <= f_tag <= fmax:
            ax.axhline(f_tag, color="gray", linewidth=0.7, linestyle=":", alpha=0.7)

    ax.set_xlim(t_axis[0], t_axis[-1])
    ax.set_ylim(fmin, fmax)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")

    fig.colorbar(
        plt.cm.ScalarMappable(
            norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap
        ),
        ax=ax,
        location="right",
        label="Post − Pre (dB)",
        fraction=0.02,
        pad=0.04,
    )

    fig.tight_layout()
    return fig
