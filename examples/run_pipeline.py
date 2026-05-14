"""
End-to-end example: load → filter → reject artifacts → bin → analyze → plot.

This script mirrors the pipeline I run on ~70 EEG recording sessions
exported from xDiva. It demonstrates each stage of the analysis with
a single condition; in practice the same code scales to many conditions
and subjects by passing a list to ``conditions=``.

Run with::

    python -m examples.run_pipeline /path/to/data
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eeg_pipeline import (
    apply_qa_mask,
    average_bins_across_trials,
    bandpass_dataset,
    fft_amplitude_spectrum,
    import_dataset,
    plot_grand_average,
    segment_into_bins,
    tag_frequency_amplitudes,
)


# --- Experiment-specific constants -----------------------------------------
# These describe the paradigm: sampling rate, trial structure, and the
# two stimulus tagging frequencies. Edit these to match a different setup.
N_BINS_PER_TRIAL = 8       # 1 prelude + 6 contrast sweeps + 1 postlude
TAG_FREQS = (6.0, 7.5)     # SSVEP tagging frequencies in Hz
N_CHANNELS = 128
BANDPASS = (0.5, 40.0)     # Hz


def main(main_dir: str) -> None:
    # In a real run, ``records`` and ``nl_items`` come from a session
    # manifest CSV; here we discover them from the directory listing.
    nl_items = sorted(p.name for p in Path(main_dir).iterdir() if p.is_dir())
    records = [
        {"subject": item.split("_")[0], "attnCond": "att1"}
        for item in nl_items
    ]

    # ----- Stage 1: load every (subject, condition) into one dict --------
    dataset = import_dataset(
        main_dir=main_dir,
        nl_items=nl_items,
        records=records,
        conditions=["c001"],
        n_channels=N_CHANNELS,
    )

    # ----- Stages 2-4: filter, mask artifacts, bin, average --------------
    bin_averages: dict[str, np.ndarray] = {}
    for key, td in dataset.items():
        # 2. Bandpass BEFORE masking — filtfilt would propagate NaNs
        #    across the whole signal otherwise.
        filtered = bandpass_dataset(td.eeg, fs=td.fs, lowcut=BANDPASS[0], highcut=BANDPASS[1])

        # 3. Replace QA-flagged samples with NaN so artifacts are
        #    excluded from every downstream NaN-aware reduction.
        from eeg_pipeline import TrialData
        masked = apply_qa_mask(TrialData(filtered, td.qa_epoch, td.n_prelude_epochs, td.fs))

        # 4. Reshape into bins and average across trials, then average
        #    across channels for a single grand-average waveform.
        bin_samples = filtered.shape[1] // N_BINS_PER_TRIAL
        binned = segment_into_bins(masked, n_bins=N_BINS_PER_TRIAL, bin_samples=bin_samples)
        per_bin = average_bins_across_trials(binned, min_good_fraction=0.5)
        bin_averages[key] = np.nanmean(per_bin, axis=-1)  # mean across channels

    # ----- Stage 5: tag-frequency amplitudes for each condition ----------
    print("\nSSVEP amplitudes at tagging frequencies (averaged across sweep bins):")
    for key, per_bin in bin_averages.items():
        # FFT each sweep bin (skip prelude=0 and postlude=last)
        sweeps = per_bin[1:-1]  # shape: (n_sweeps, bin_samples)
        td_fs = dataset[key].fs
        freqs, spec = fft_amplitude_spectrum(sweeps, fs=td_fs)
        amps = tag_frequency_amplitudes(freqs, spec, tag_freqs=TAG_FREQS, n_harmonics=2)
        summary = ", ".join(
            f"{f:.1f}Hz={np.nanmean(a):.2f}µV" for f, a in amps.items()
        )
        print(f"  {key}: {summary}")

    # ----- Stage 6: grand average plot -----------------------------------
    fig = plot_grand_average(
        bin_averages,
        fs=next(iter(dataset.values())).fs,
        sweep_bins=tuple(range(1, N_BINS_PER_TRIAL - 1)),
        tag_freqs=TAG_FREQS,
        title=f"Grand average — {len(bin_averages)} sessions",
    )
    fig.savefig("grand_average.png", bbox_inches="tight")
    plt.close(fig)
    print("\nSaved figure to grand_average.png")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
