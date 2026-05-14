"""EEG time-frequency analysis pipeline for xDiva-exported data."""

from .pipeline import (
    TrialData,
    apply_qa_mask,
    average_bins_across_trials,
    bandpass_dataset,
    bandpass_filter,
    expand_qa_mask,
    fft_amplitude_spectrum,
    get_matl_subfolder,
    get_sorted_trial_files,
    import_dataset,
    load_trials,
    segment_into_bins,
    split_trials_into_timeblocks,
    tag_frequency_amplitudes,
)
from .plotting import plot_grand_average, plot_contrast_response, plot_spectrogram, plot_spectrogram_trials, plot_spectrogram_diff

__all__ = [
    "TrialData",
    "apply_qa_mask",
    "average_bins_across_trials",
    "bandpass_dataset",
    "bandpass_filter",
    "expand_qa_mask",
    "fft_amplitude_spectrum",
    "get_matl_subfolder",
    "get_sorted_trial_files",
    "import_dataset",
    "load_trials",
    "plot_contrast_response",
    "plot_grand_average",
    "plot_spectrogram",
    "plot_spectrogram_trials",
    "plot_spectrogram_diff",
    "segment_into_bins",
    "split_trials_into_timeblocks",
    "tag_frequency_amplitudes",
]

__version__ = "0.1.0"
