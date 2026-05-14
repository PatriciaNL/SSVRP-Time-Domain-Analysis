"""
EEG Time-Frequency Analysis Pipeline for xDiva-Exported Data
=============================================================

End-to-end pipeline for loading, artifact-rejecting, filtering, and
analyzing multichannel EEG recordings exported from xDiva as single-trial
``.mat`` files.

The pipeline is built around the xDiva data format described in the
official xDiva manual (``Manual_xDivaData.pdf``). Key design choices:

* **Quality assurance is enforced end-to-end.** xDiva exports a per-epoch,
  per-channel ``IsEpochOK`` matrix flagging artifact-contaminated samples.
  This pipeline expands those flags to the sample level and propagates them
  through filtering, binning, and FFT averaging via NaN-masking, so
  artifactual data never contaminates downstream estimates.

* **Frequency-tagged paradigm aware.** Designed for steady-state visual
  evoked potential (SSVEP) experiments with two tagging frequencies
  (here, 6 Hz and 7.5 Hz). Spectral analysis is bin-resolved so contrast
  sweeps can be analyzed independently of prelude/postlude segments.

* **Scales to many subjects.** Returns plain NumPy arrays in dictionaries
  keyed by subject/condition, so the same pipeline runs identically over
  one dataset or seventy.

Author : Lina (data analyst portfolio project)
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TrialData:
    """
    Container bundling a subject/condition's EEG trials with their QA mask.

    Keeping the EEG and QA arrays together (rather than in parallel
    dictionaries) prevents the two from drifting out of sync as the
    pipeline transforms the data.

    Attributes
    ----------
    eeg : np.ndarray
        EEG signal in microvolts, shape ``(n_trials, n_samples, n_channels)``.
    qa_epoch : np.ndarray
        Boolean QA mask at the epoch level, shape
        ``(n_trials, n_epochs, n_channels)``. ``True`` means the epoch is
        artifact-free for that channel.
    n_prelude_epochs : int
        Number of prelude epochs at the start of each trial. The same
        number of postlude epochs sits at the end (per xDiva convention).
    fs : float
        Sampling rate in Hz.
    """

    eeg: np.ndarray
    qa_epoch: np.ndarray
    n_prelude_epochs: int
    fs: float

    @property
    def samples_per_epoch(self) -> int:
        """Number of samples per QA epoch (always integer per xDiva)."""
        return self.eeg.shape[1] // self.qa_epoch.shape[1]


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def get_matl_subfolder(subject_folder: str) -> str:
    """
    Locate the MATL export subfolder inside a subject's session directory.

    xDiva writes single-trial ``.mat`` files into a folder whose name
    contains the substring ``"MATL"``. The exact name varies across
    sessions, so this helper resolves it by pattern.

    Parameters
    ----------
    subject_folder : str
        Path to the top-level session folder for one subject.

    Returns
    -------
    str
        Absolute path to the MATL subfolder.

    Raises
    ------
    FileNotFoundError
        If no MATL-containing subfolder exists.
    """
    for entry in os.scandir(subject_folder):
        if entry.is_dir() and "MATL" in entry.name:
            return entry.path
    raise FileNotFoundError(f"No MATL subfolder found in: {subject_folder}")


def get_sorted_trial_files(matl_path: str, condition: str = "c001") -> list[str]:
    """
    List the single-trial ``.mat`` files for one condition, in trial order.

    xDiva names trial files ``Raw_cXXX_tYYY.mat`` where ``XXX`` is a
    1-based 3-digit condition number and ``YYY`` is a 1-based 3-digit
    trial number. Trial numbers may have gaps (the manual notes this
    explicitly), so we sort numerically rather than relying on
    lexicographic order or assuming contiguous numbering.

    Parameters
    ----------
    matl_path : str
        Path to the MATL directory containing trial ``.mat`` files.
    condition : str
        Condition code to filter by (e.g. ``"c001"``, ``"c002"``).

    Returns
    -------
    list[str]
        Filenames sorted in ascending trial order.
    """
    pattern = rf"Raw_{condition}_t\d{{3}}\.mat"
    mat_files = [f.name for f in os.scandir(matl_path) if f.is_file()]
    trial_files = [f for f in mat_files if re.fullmatch(pattern, f)]
    return sorted(
        trial_files,
        key=lambda f: int(re.search(r"_t(\d{3})\.mat$", f).group(1)),
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_trials(
    matl_path: str,
    trial_files: list[str],
    n_channels: int = 128,
    uv_scale: float = 1.0,
) -> TrialData:
    """
    Load and scale a set of single-trial ``.mat`` files.

    Each xDiva trial file stores raw 16-bit integer samples plus per-channel
    amplitude (``Ampl``) and DC-offset (``Shift``) coefficients. The
    physical signal is recovered as

    .. math::

        \\mathrm{EEG} = (\\mathrm{RawTrial} + \\mathrm{Shift}) \\cdot \\mathrm{Ampl}

    The trailing analog channels (EOG, response buttons, etc.) are dropped
    by slicing to the first ``n_channels`` columns. The ``IsEpochOK``
    quality-assurance matrix is sliced to the same channel range so it
    remains aligned with the EEG.

    Parameters
    ----------
    matl_path : str
        Directory containing the trial files.
    trial_files : list[str]
        Filenames to load, in trial order.
    n_channels : int, default 128
        Number of EEG channels to retain. xDiva stores EEG channels in
        the leading columns, so this strips off auxiliary signals.
    uv_scale : float, default 1.0
        Multiplicative factor to convert ``DataUnitStr`` into microvolts.
        Use ``1e6`` if the file stores volts, ``1.0`` if microvolts.

    Returns
    -------
    TrialData
        EEG data, per-epoch QA mask, prelude length, and sampling rate
        bundled together.

    Notes
    -----
    All trials of a given condition are guaranteed by xDiva to have the
    same ``nmb_of_samples`` and ``NmbEpochs``, which is why ``np.stack``
    is safe here.
    """
    eeg_list: list[np.ndarray] = []
    qa_list: list[np.ndarray] = []
    prelude_counts: list[int] = []
    fs_values: list[float] = []

    for filename in trial_files:
        data = scipy.io.loadmat(
            os.path.join(matl_path, filename),
            squeeze_me=True,
            struct_as_record=False,
        )
        if "RawTrial" not in data:
            continue

        # --- Recover physical EEG signal in microvolts -------------------
        raw = data["RawTrial"].astype(np.float64)
        eeg = (raw + data["Shift"]) * data["Ampl"]
        eeg = eeg[:, :n_channels] * uv_scale

        # --- Slice the QA mask to match the kept EEG channels ------------
        # IsEpochOK shape: (NmbEpochs, nmb_QA_channels). The manual
        # guarantees nmb_QA_channels >= NmbChanEEG, so this slice is safe.
        qa = np.asarray(data["IsEpochOK"])[:, :n_channels].astype(bool)

        eeg_list.append(eeg)
        qa_list.append(qa)
        prelude_counts.append(int(np.atleast_1d(data["NmbPreludeEpochs"])[0]))
        fs_values.append(float(np.atleast_1d(data["FreqHz"])[0]))

    if not eeg_list:
        raise ValueError(f"No trial files with RawTrial loaded from {matl_path}")

    # Sanity checks: prelude and sampling rate should be identical across
    # trials of one condition. If not, something is wrong upstream.
    if len(set(prelude_counts)) != 1:
        raise ValueError(f"Inconsistent NmbPreludeEpochs across trials: {set(prelude_counts)}")
    if len(set(fs_values)) != 1:
        raise ValueError(f"Inconsistent sampling rates across trials: {set(fs_values)}")

    return TrialData(
        eeg=np.stack(eeg_list, axis=0).astype(np.float32),
        qa_epoch=np.stack(qa_list, axis=0),
        n_prelude_epochs=prelude_counts[0],
        fs=fs_values[0],
    )


def import_dataset(
    main_dir: str,
    nl_items: list[str],
    records: list[dict],
    conditions: str | Iterable[str] = ("c001",),
    n_channels: int = 128,
    uv_scale: float = 1.0,
    verbose: bool = True,
) -> dict[str, TrialData]:
    """
    Load every (subject × condition) combination into a flat dictionary.

    Parameters
    ----------
    main_dir : str
        Root directory containing one subfolder per session.
    nl_items : list[str]
        Session subfolder names, in the same order as ``records``.
    records : list[dict]
        Per-session metadata. Each dict must contain ``"subject"`` and
        ``"attnCond"`` keys, used to build the dictionary keys.
    conditions : str or iterable of str
        Condition codes to load (e.g. ``"c001"`` or ``["c001", "c002"]``).
    n_channels : int, default 128
        Number of EEG channels to retain.
    uv_scale : float, default 1.0
        See :func:`load_trials`.
    verbose : bool, default True
        Print per-key progress.

    Returns
    -------
    dict[str, TrialData]
        Keys of the form ``"nl-<subject>_<attnCond>_<condition>"``.
    """
    if isinstance(conditions, str):
        conditions = [conditions]

    out: dict[str, TrialData] = {}

    for idx, nl_item in enumerate(nl_items):
        subject_id = records[idx]["subject"]
        attn_id = records[idx]["attnCond"]

        matl_path = get_matl_subfolder(os.path.join(main_dir, nl_item))

        for condition in conditions:
            key = f"nl-{subject_id}_{attn_id}_{condition}"
            trial_files = get_sorted_trial_files(matl_path, condition=condition)
            if not trial_files:
                if verbose:
                    print(f"[skip] {key}: no files matching {condition}")
                continue

            td = load_trials(
                matl_path,
                trial_files,
                n_channels=n_channels,
                uv_scale=uv_scale,
            )
            out[key] = td

            if verbose:
                pct_good = 100 * td.qa_epoch.mean()
                print(
                    f"[ok]   {key}: {td.eeg.shape[0]} trials, "
                    f"shape={td.eeg.shape}, {pct_good:.1f}% epochs clean"
                )

    return out


# ---------------------------------------------------------------------------
# Artifact rejection
# ---------------------------------------------------------------------------

def expand_qa_mask(qa_epoch: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Upsample a per-epoch QA mask to a per-sample boolean mask.

    xDiva's ``IsEpochOK`` flags artifacts at the epoch level (one
    stimulus cycle each), but filtering and FFTs operate at the sample
    level. Per the xDiva manual, the trial length is always an integer
    multiple of ``NmbEpochs``, so each epoch flag tiles a fixed number
    of samples.

    Parameters
    ----------
    qa_epoch : np.ndarray
        Boolean mask of shape ``(n_trials, n_epochs, n_channels)``.
    n_samples : int
        Number of samples per trial in the EEG array.

    Returns
    -------
    np.ndarray
        Boolean mask of shape ``(n_trials, n_samples, n_channels)``.

    Raises
    ------
    ValueError
        If ``n_samples`` is not an integer multiple of ``n_epochs``.
    """
    n_trials, n_epochs, n_channels = qa_epoch.shape
    if n_samples % n_epochs != 0:
        raise ValueError(
            f"n_samples ({n_samples}) is not a multiple of n_epochs ({n_epochs}); "
            "the xDiva file appears malformed."
        )
    samples_per_epoch = n_samples // n_epochs
    return np.repeat(qa_epoch, samples_per_epoch, axis=1)


def apply_qa_mask(td: TrialData) -> np.ndarray:
    """
    Return an EEG array with artifact-flagged samples replaced by NaN.

    NaN-masking lets the rest of the pipeline use ``np.nanmean`` /
    ``np.nanstd`` to ignore artifacts without dropping channels or
    trials, preserving the maximum amount of clean data.

    Parameters
    ----------
    td : TrialData
        Loaded trial data.

    Returns
    -------
    np.ndarray
        EEG array of shape ``(n_trials, n_samples, n_channels)`` in
        ``float32``, with bad samples set to ``np.nan``.
    """
    sample_mask = expand_qa_mask(td.qa_epoch, td.eeg.shape[1])
    out = td.eeg.astype(np.float32, copy=True)
    out[~sample_mask] = np.nan
    return out


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """
    Apply a zero-phase Butterworth band-pass filter.

    Uses ``scipy.signal.filtfilt`` so the output has no group delay,
    which preserves the timing of evoked components.

    Parameters
    ----------
    signal : np.ndarray
        1-D signal or 2-D array filtered along ``axis=0``.
    fs : float
        Sampling rate in Hz.
    lowcut, highcut : float
        Pass-band edges in Hz.
    order : int, default 4
        Filter order (effective order is doubled by ``filtfilt``).

    Returns
    -------
    np.ndarray
        Filtered signal with the same shape as the input.
    """
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    axis = 0 if signal.ndim > 1 else -1
    return filtfilt(b, a, signal, axis=axis)


def bandpass_dataset(
    eeg: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """
    Vectorized band-pass over all trials and channels of one condition.

    Filtering is performed *before* the QA mask is applied, because
    ``filtfilt`` propagates NaNs across the entire signal. The recommended
    order is therefore: load → filter → mask → analyze.

    Parameters
    ----------
    eeg : np.ndarray
        Array of shape ``(n_trials, n_samples, n_channels)``.
    fs : float
        Sampling rate in Hz.
    lowcut, highcut : float
        Pass-band edges in Hz.
    order : int, default 4
        Butterworth order.

    Returns
    -------
    np.ndarray
        Filtered EEG, same shape as input.
    """
    nyq = fs / 2
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    # filtfilt is vectorized: apply once along the time axis for the whole
    # (n_trials, n_samples, n_channels) cube. Much faster than a Python loop.
    return filtfilt(b, a, eeg, axis=1).astype(eeg.dtype)


# ---------------------------------------------------------------------------
# Bin segmentation and time-frequency analysis
# ---------------------------------------------------------------------------

def segment_into_bins(
    eeg: np.ndarray,
    n_bins: int,
    bin_samples: int,
) -> np.ndarray:
    """
    Reshape a continuous trial into a stack of contrast-sweep bins.

    The xDiva paradigm used here divides each trial into ``n_bins``
    contiguous segments. For this dataset, bin 1 is the prelude, bins
    2-7 are the contrast sweeps, and the last bin is the postlude.

    Parameters
    ----------
    eeg : np.ndarray
        Array of shape ``(n_trials, n_samples, n_channels)`` where
        ``n_samples == n_bins * bin_samples``.
    n_bins : int
        Number of bins per trial (e.g. 8 for prelude + 6 sweeps + postlude).
    bin_samples : int
        Number of samples per bin.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_trials, n_bins, bin_samples, n_channels)``.
    """
    n_trials, n_samples, n_channels = eeg.shape
    expected = n_bins * bin_samples
    if n_samples != expected:
        raise ValueError(
            f"n_samples={n_samples} does not equal n_bins*bin_samples={expected}"
        )
    return eeg.reshape(n_trials, n_bins, bin_samples, n_channels)


def average_bins_across_trials(
    binned: np.ndarray,
    min_good_fraction: float = 0.5,
) -> np.ndarray:
    """
    Average a binned array across trials, ignoring NaN-masked artifacts.

    Cells where fewer than ``min_good_fraction`` of trials contributed a
    valid (non-NaN) sample at a given time point are set to NaN, so that
    averages computed from very few trials don't pollute downstream plots.

    Parameters
    ----------
    binned : np.ndarray
        Array of shape ``(n_trials, n_bins, bin_samples, n_channels)``.
    min_good_fraction : float, default 0.5
        Minimum fraction of trials that must contribute a clean sample
        for the average at that (bin, time, channel) cell to be kept.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_bins, bin_samples, n_channels)``.
    """
    n_trials = binned.shape[0]
    valid_count = np.sum(~np.isnan(binned), axis=0)
    avg = np.nanmean(binned, axis=0)
    avg[valid_count < min_good_fraction * n_trials] = np.nan
    return avg


def split_trials_into_timeblocks(
    binned: np.ndarray,
    n_timeblocks: int,
    min_good_fraction: float = 0.5,
) -> np.ndarray:
    """
    Split trials chronologically into N timeblocks and average within each.

    Useful for tracking how the SSVEP response evolves over the course
    of a session — for example, adaptation, fatigue, or attention drift.
    With ``n_timeblocks=2`` this gives a classic Pre/Post contrast; larger
    values give a finer-grained time course across the session.

    Trials are assigned to timeblocks by their position in the trial axis
    (assumed to be chronological after sorting in :func:`load_trials`).
    If the number of trials does not divide evenly by ``n_timeblocks``,
    the remainder is distributed across the earliest blocks (so block 1
    may have one more trial than block N).

    Parameters
    ----------
    binned : np.ndarray
        Array of shape ``(n_trials, n_bins, bin_samples, n_channels)``.
    n_timeblocks : int
        Number of chronological chunks to split the trials into.
        Must be at least 1 and at most ``n_trials``.
    min_good_fraction : float, default 0.5
        Minimum fraction of *trials in that timeblock* that must
        contribute a clean sample for the average to be kept.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_timeblocks, n_bins, bin_samples, n_channels)``.
        Cells with insufficient clean data are NaN.
    """
    n_trials = binned.shape[0]
    if not 1 <= n_timeblocks <= n_trials:
        raise ValueError(
            f"n_timeblocks ({n_timeblocks}) must be between 1 and "
            f"n_trials ({n_trials})."
        )

    # np.array_split distributes a non-divisible remainder across the
    # earliest chunks (e.g., 25 trials into 6 blocks → [5,4,4,4,4,4]).
    splits = np.array_split(np.arange(n_trials), n_timeblocks)

    out = np.empty(
        (n_timeblocks, *binned.shape[1:]),
        dtype=binned.dtype,
    )
    for i, idx in enumerate(splits):
        chunk = binned[idx]
        valid_count = np.sum(~np.isnan(chunk), axis=0)
        avg = np.nanmean(chunk, axis=0)
        avg[valid_count < min_good_fraction * len(idx)] = np.nan
        out[i] = avg

    return out


def fft_amplitude_spectrum(
    eeg_block: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the single-sided amplitude spectrum of a time-domain block.

    Parameters
    ----------
    eeg_block : np.ndarray
        Time-domain signal. The FFT is computed along the *last* axis,
        so reshape your data accordingly before calling.
    fs : float
        Sampling rate in Hz.

    Returns
    -------
    freqs : np.ndarray
        Frequency bins in Hz.
    amplitude : np.ndarray
        Amplitude spectrum, normalized by block length so values are
        directly comparable across blocks of different sizes.
    """
    n = eeg_block.shape[-1]
    spectrum = np.abs(np.fft.rfft(eeg_block, axis=-1)) / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, spectrum


def tag_frequency_amplitudes(
    freqs: np.ndarray,
    spectrum: np.ndarray,
    tag_freqs: tuple[float, ...] = (6.0, 7.5),
    n_harmonics: int = 2,
    tol: float = 0.25,
) -> dict[float, np.ndarray]:
    """
    Pick out the amplitude at each tagging frequency and its harmonics.

    For SSVEP analysis, the power at the stimulus frequency (and its
    integer harmonics) is the signal of interest. This helper returns a
    mapping from each target frequency to its amplitude in ``spectrum``,
    selecting the closest FFT bin within ``tol`` Hz.

    Parameters
    ----------
    freqs : np.ndarray
        Output of :func:`fft_amplitude_spectrum`.
    spectrum : np.ndarray
        Amplitude spectrum with frequency on the *last* axis.
    tag_freqs : tuple of float
        Fundamental tagging frequencies in Hz.
    n_harmonics : int, default 2
        How many harmonics to return per fundamental (e.g. 2 → f and 2f).
    tol : float, default 0.25
        Maximum allowed Hz distance between the requested frequency and
        the nearest FFT bin. If exceeded, the value is NaN.

    Returns
    -------
    dict[float, np.ndarray]
        Maps each (harmonic) frequency in Hz to its amplitude. The
        amplitude array has the leading shape of ``spectrum`` minus the
        frequency axis.
    """
    out: dict[float, np.ndarray] = {}
    for f0 in tag_freqs:
        for h in range(1, n_harmonics + 1):
            target = f0 * h
            idx = int(np.argmin(np.abs(freqs - target)))
            if abs(freqs[idx] - target) > tol:
                out[target] = np.full(spectrum.shape[:-1], np.nan)
            else:
                out[target] = spectrum[..., idx]
    return out
