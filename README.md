# EEG Time-Frequency Analysis Pipeline

> A reproducible pipeline for loading, artifact-rejecting, and spectrally analyzing
> multichannel EEG recordings exported from [xDiva](https://sourceforge.net/projects/xdiva/),
> built for a steady-state visual evoked potential (SSVEP) experiment with two
> frequency-tagged stimuli (6 Hz and 7.5 Hz).

This repository scales from a single recording to **70+ sessions** with no code
changes — the same functions run identically over one dataset or many.

![Grand average across simulated sessions](docs/grand_average_demo.png)

*Demo output from `examples/run_pipeline.py` on synthetic SSVEP data: clean peaks at 6 Hz and 7.5 Hz, with amplitude growing across contrast-sweep bins.*

---

## What this project shows

| | |
|---|---|
| **Data engineering** | Parses a non-trivial vendor binary format (xDiva `.mat`) according to its published spec; handles per-channel scaling, gap-tolerant trial enumeration, and multi-subject batching. |
| **Statistical rigor** | Quality-assurance flags from the recording software are propagated end-to-end via NaN-masking, so artifacts cannot contaminate filtered signals, bin averages, or FFT spectra. |
| **Performance** | Vectorized `filtfilt` over a full `(trials × samples × channels)` cube replaces a nested Python loop, cutting filter time by an order of magnitude on real datasets. |
| **Reproducibility** | Pure-functional design (no global state); deterministic outputs; type hints and docstrings on every public function. |

---

## The problem this pipeline solves

xDiva exports raw EEG alongside a quality-assurance matrix called `IsEpochOK`,
flagging which epochs are artifact-contaminated for which channels. **The flags
are easy to load and easy to forget about** — and if you forget about them, your
"clean" averages silently include eye blinks, muscle artifacts, and electrode
pops.

This pipeline closes that gap by:

1. Loading `IsEpochOK` alongside the EEG inside a single `TrialData` container,
   so the two arrays cannot drift out of sync.
2. Expanding the per-epoch flags to a per-sample boolean mask (xDiva guarantees
   trial length is an integer multiple of epoch length, so this is exact).
3. Replacing flagged samples with `NaN` after band-pass filtering and using
   `np.nanmean` / `np.nanstd` for every downstream reduction.
4. Dropping bin averages where fewer than 50% of trials contributed clean data,
   so a "mean of one trial" never appears in a plot.

The result: every amplitude estimate, every grand-average waveform, every
tag-frequency response is computed exclusively from artifact-free samples,
without throwing away whole trials or channels unnecessarily.

---

## Pipeline overview

```
  ┌─────────────────┐   ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌─────────┐
  │  xDiva .mat     │ → │  Load &  │ → │ Bandpass  │ → │ Apply QA │ → │  Bin &  │
  │  (per trial)    │   │  scale   │   │ 0.5–40 Hz │   │  mask    │   │ average │
  └─────────────────┘   └──────────┘   └───────────┘   └──────────┘   └─────────┘
                                                                            │
                              ┌──────────────────┬────────────────┐         │
                              ▼                  ▼                ▼         │
                       Tag-frequency       FFT spectra       Grand averages ◀
                          amplitudes        per bin            (with SEM)
```

Filtering happens **before** masking on purpose: `filtfilt` is zero-phase but
propagates NaNs across the whole signal, so masking has to come second.

---

## Installation

```bash
git clone https://github.com/<you>/eeg-pipeline.git
cd eeg-pipeline
pip install -e .
```

Dependencies: `numpy`, `scipy`, `matplotlib`. Python 3.10+.

---

## Quick start

```python
from eeg_pipeline import (
    import_dataset, bandpass_dataset, apply_qa_mask, TrialData,
    segment_into_bins, average_bins_across_trials,
    fft_amplitude_spectrum, tag_frequency_amplitudes,
    plot_grand_average,
)

# 1. Load every (subject, condition) into a flat dict
dataset = import_dataset(
    main_dir="/path/to/sessions",
    nl_items=session_folders,
    records=session_metadata,
    conditions=["c001", "c002", "c003"],
)

# 2. Per session: filter, mask, bin, average
bin_averages = {}
for key, td in dataset.items():
    filtered = bandpass_dataset(td.eeg, fs=td.fs, lowcut=0.5, highcut=40.0)
    masked   = apply_qa_mask(TrialData(filtered, td.qa_epoch, td.n_prelude_epochs, td.fs))
    binned   = segment_into_bins(masked, n_bins=8, bin_samples=filtered.shape[1] // 8)
    bin_averages[key] = average_bins_across_trials(binned, min_good_fraction=0.5)

# 3. Pull out SSVEP responses at the tagging frequencies
freqs, spec = fft_amplitude_spectrum(bin_averages["nl-S01_att1_c001"][1:-1], fs=td.fs)
amps = tag_frequency_amplitudes(freqs, spec, tag_freqs=(6.0, 7.5), n_harmonics=2)
# → {6.0: ..., 12.0: ..., 7.5: ..., 15.0: ...}

# 4. Visualize the grand average across all sessions
fig = plot_grand_average(bin_averages, fs=td.fs)
fig.savefig("grand_average.png")
```

A full runnable example lives in [`examples/run_pipeline.py`](examples/run_pipeline.py).

---

## File format reference

The loader implements the xDiva `Raw_cXXX_tYYY.mat` format documented in
[`docs/Manual_xDivaData.pdf`](docs/Manual_xDivaData.pdf). Key fields used:

| Variable | Role in the pipeline |
|---|---|
| `RawTrial`, `Ampl`, `Shift` | Recovered as `EEG = (RawTrial + Shift) * Ampl` to get physical units. |
| `IsEpochOK` | Per-epoch, per-channel artifact mask. Drives the entire QA stage. |
| `NmbChanEEG` | Number of EEG channels (the trailing analog channels are EOG/aux and dropped). |
| `NmbPreludeEpochs` | Identifies the prelude/postlude epochs to exclude from spectral analysis. |
| `FreqHz` | Sampling rate, used for filter design and FFT frequency axis. |

---

## Repository layout

```
eeg-pipeline/
├── eeg_pipeline/
│   ├── __init__.py        # public API
│   ├── pipeline.py        # loading, filtering, QA masking, FFT
│   └── plotting.py        # grand-average visualizations
├── examples/
│   └── run_pipeline.py    # end-to-end runnable script
├── docs/
│   └── Manual_xDivaData.pdf
└── README.md
```

---

## Design notes

**Why a `TrialData` dataclass instead of parallel dictionaries?**
The original code stored EEG and QA flags in separate variables and lost
the QA flags in `import_raw_timeseries`. Bundling them into one object
makes it impossible to forget — every function that takes a `TrialData`
gets the QA mask "for free".

**Why NaN-masking instead of dropping bad epochs?**
The QA mask is per-channel: an epoch can be clean on channel 5 and bad on
channel 47. Dropping the whole epoch loses good data; dropping the whole
channel loses spatial information. NaN-masking preserves both, at the
cost of requiring NaN-aware reductions everywhere — which is a one-line
change (`np.mean` → `np.nanmean`).

**Why does filtering come before masking?**
`scipy.signal.filtfilt` propagates NaNs across the entire filter response,
so a single bad sample would null out the whole trial. Filtering on the raw
signal first, then masking, gives clean filtered values for every clean sample.

---

## License

MIT.
