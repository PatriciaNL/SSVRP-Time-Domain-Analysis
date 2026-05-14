"""
Unit tests for the QA masking and binning logic.

These tests use synthetic data so they run without any real .mat files.
The key invariant being tested: artifact-flagged samples must be excluded
from every downstream reduction.
"""

from __future__ import annotations

import numpy as np
import pytest

from eeg_pipeline import (
    TrialData,
    apply_qa_mask,
    average_bins_across_trials,
    bandpass_dataset,
    expand_qa_mask,
    fft_amplitude_spectrum,
    segment_into_bins,
    tag_frequency_amplitudes,
)


# --- expand_qa_mask --------------------------------------------------------

def test_expand_qa_mask_tiles_correctly():
    qa = np.array([[[True, False], [False, True]]])  # 1 trial, 2 epochs, 2 channels
    expanded = expand_qa_mask(qa, n_samples=6)
    # Each epoch should tile 3 samples (6 / 2)
    assert expanded.shape == (1, 6, 2)
    assert expanded[0, :3, 0].all() and not expanded[0, 3:, 0].any()
    assert not expanded[0, :3, 1].any() and expanded[0, 3:, 1].all()


def test_expand_qa_mask_rejects_non_divisible():
    qa = np.ones((1, 3, 2), dtype=bool)
    with pytest.raises(ValueError):
        expand_qa_mask(qa, n_samples=10)  # 10 % 3 != 0


# --- apply_qa_mask ---------------------------------------------------------

def test_apply_qa_mask_replaces_bad_with_nan():
    eeg = np.ones((1, 4, 2), dtype=np.float32)
    qa = np.array([[[True, False], [True, False]]])  # ch 1 entirely bad
    td = TrialData(eeg=eeg, qa_epoch=qa, n_prelude_epochs=0, fs=100.0)
    masked = apply_qa_mask(td)
    assert not np.isnan(masked[0, :, 0]).any()
    assert np.isnan(masked[0, :, 1]).all()


# --- bandpass + mask ordering ---------------------------------------------

def test_filter_then_mask_preserves_clean_samples():
    """
    Filtering a NaN-containing signal would propagate NaNs everywhere.
    The pipeline order (filter first, then mask) avoids this.
    """
    rng = np.random.default_rng(0)
    fs = 200.0
    eeg = rng.standard_normal((2, 400, 4)).astype(np.float32)
    qa = np.ones((2, 8, 4), dtype=bool)
    qa[0, 3, 1] = False  # one bad epoch on one channel
    td = TrialData(eeg=eeg, qa_epoch=qa, n_prelude_epochs=0, fs=fs)

    filtered = bandpass_dataset(td.eeg, fs=fs, lowcut=1.0, highcut=40.0)
    assert not np.isnan(filtered).any(), "Filter should produce no NaNs"

    masked = apply_qa_mask(TrialData(filtered, qa, 0, fs))
    # Bad samples become NaN, clean samples stay finite
    assert np.isnan(masked[0, 150:200, 1]).all()  # epoch 3 = samples 150-199
    assert np.isfinite(masked[0, :150, 1]).all()
    assert np.isfinite(masked[0, :, 0]).all()


# --- segment_into_bins -----------------------------------------------------

def test_segment_into_bins_shape():
    eeg = np.zeros((3, 800, 4), dtype=np.float32)
    binned = segment_into_bins(eeg, n_bins=8, bin_samples=100)
    assert binned.shape == (3, 8, 100, 4)


def test_segment_into_bins_validates_length():
    eeg = np.zeros((3, 799, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        segment_into_bins(eeg, n_bins=8, bin_samples=100)


# --- average_bins_across_trials -------------------------------------------

def test_average_drops_underrepresented_cells():
    # 4 trials, 1 bin, 2 samples, 1 channel.
    # First sample: 3/4 trials valid → kept.
    # Second sample: 1/4 trials valid → dropped (below 0.5 threshold).
    binned = np.array([
        [[[1.0], [1.0]]],
        [[[2.0], [np.nan]]],
        [[[3.0], [np.nan]]],
        [[[np.nan], [np.nan]]],
    ])  # shape (4, 1, 2, 1)
    avg = average_bins_across_trials(binned, min_good_fraction=0.5)
    assert avg.shape == (1, 2, 1)
    assert avg[0, 0, 0] == pytest.approx(2.0)  # mean of 1, 2, 3
    assert np.isnan(avg[0, 1, 0])              # dropped


# --- FFT and tag-frequency lookup -----------------------------------------

def test_tag_frequency_recovers_known_sinusoid():
    """A pure 6 Hz sine should produce a clear peak at 6 Hz."""
    fs = 256.0
    n = 1024
    t = np.arange(n) / fs
    signal = np.sin(2 * np.pi * 6.0 * t).astype(np.float32)
    freqs, spec = fft_amplitude_spectrum(signal, fs=fs)
    amps = tag_frequency_amplitudes(freqs, spec, tag_freqs=(6.0, 7.5), n_harmonics=1)
    assert amps[6.0] > amps[7.5] * 5  # clearly stronger at the tag frequency
