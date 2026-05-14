# EEG Processing Pipelines — xDiva Data (SSVRP)

## Session Structure

An xDiva session contains multiple **conditions** (stimulus types), each presented across multiple **trials** (single stimulus presentations). Trials are grouped into **run-time segments** (continuous recording blocks). Data flows from raw EEG → artifact detection → derived processed types.

**Data types produced per session:**
| Type | File pattern | Format |
|------|-------------|--------|
| Raw EEG + QA | `Raw_cXXX_tYYY.mat` | MATLAB `.mat` |
| Axx (single-trial) | `Axx_cNNN_trials.mat` | MATLAB `.mat` |
| Axx (condition avg) | `Axx_cNNN.mat` | MATLAB `.mat` |
| RLS | `RLS_cNNN.txt` | Tab-delimited `.txt` |
| DFT | `DFT_cNNN.txt` | Tab-delimited `.txt` |
| Run-time Segment | `RTSeg_sNNN.mat` | MATLAB `.mat` |

`XXX`/`YYY`/`NNN` = 1-based, zero-padded 3-digit integers. Gaps in numbering may exist.

---

## Data Types

### 1. Raw EEG & Quality Assurance (QA)

**Source files:** `Raw_cXXX_tYYY.mat` — one file per condition × trial.

**Variables loaded from file:**

| Variable | Type | Shape | Description |
|----------|------|-------|-------------|
| `RawTrial` | int16 | `(nmb_samples, nmb_analog_ch)` | Raw ADC samples; EEG channels are first columns |
| `Ampl` | float64 | `(nmb_analog_ch,)` | Amplitude scaling coefficients |
| `Shift` | float64 | `(nmb_analog_ch,)` | DC offset coefficients |
| `NmbChanEEG` | scalar | — | Number of EEG channels (≤ nmb_analog_ch) |
| `NmbEpochs` | scalar | — | Total QA epochs in trial |
| `NmbPreludeEpochs` | scalar | — | QA epochs in prelude/postlude |
| `IsEpochOK` | uint8 | `(NmbEpochs, nmb_QA_ch)` | 1 = artifact-free epoch, 0 = artifact |
| `FreqHz` | float64 | — | Sampling rate in Hz |
| `DataUnitStr` | str | — | `"Volts"`, `"microVolts"`, `"AmpsPerSqMtr"`, `"picoAmpsPerSqMtr"` |
| `inpStates` | uint32 | `(nmb_inputs, NmbEpochs)` | Binary sequence conditions only |
| `OddStepData` | float64 | `(nmb_coreSteps, 3)` | Col1=odd step flag, Col2=response flag, Col3=response time (s) |

**Key formula — convert raw to physical units:**
```python
EEG = (RawTrial + Shift) * Ampl  # shape: (nmb_samples, nmb_analog_ch)
EEG_only = EEG[:, :NmbChanEEG]   # keep EEG channels only
```

**Constraints:**
- `nmb_samples % NmbEpochs == 0` (trial length is integer multiple of epoch count)
- All trials of a condition share the same `nmb_samples` and `NmbEpochs`
- `nmb_QA_ch >= NmbChanEEG` always

#### Time Domain Outputs — Raw EEG Pipeline

| Output | Shape | Description |
|--------|-------|-------------|
| `eeg_uv` | `(nmb_samples, NmbChanEEG)` | Scaled EEG in physical units |
| `epoch_mask` | `(NmbEpochs, NmbChanEEG)` | Boolean artifact mask from `IsEpochOK` |
| `clean_epochs` | `(n_good_epochs, samples_per_epoch, NmbChanEEG)` | Artifact-rejected epochs |
| `erp` | `(samples_per_epoch, NmbChanEEG)` | Trial-average ERP across clean epochs |

---

### 2. Axx Data Type

Axx encodes the **steady-state EEG response** as both a time-domain waveform and a frequency-domain spectrum, per channel, per trial.

**Source files:**
- `Axx_cNNN_trials.mat` — single-trial data
- `Axx_cNNN.mat` — condition averages

**Shared variables (both file types):**

| Variable | Type | Description |
|----------|------|-------------|
| `cndNmb` | float64 | Condition number |
| `dFHz` | float64 | Frequency resolution (Hz) — spectral bin width |
| `dTms` | float64 | Waveform sampling interval = 1/DAQ_rate (ms) |
| `i1F1` | float64 | 0-based spectral bin index for F1 stimulus frequency |
| `i1F2` | float64 | 0-based spectral bin index for F2 stimulus frequency |
| `nCh` | float64 | Number of EEG channels |
| `nFr` | float64 | Number of frequency bins |
| `nT` | float64 | Number of waveform time points |
| `nTrl` | float64 | Number of trials (single-trial files only) |
| `DataUnitStr` | str | Data units |

**MATLAB → Python index correction:** xDiva exports 0-based `i1F1`/`i1F2`; Python arrays are also 0-based, so use directly. To get harmonic `n` of F1: `Amp[n * int(i1F1), :, :]`.

#### 2a. Time Domain — Axx Waveform

| Variable | Type | Shape (single-trial) | Shape (avg) | Description |
|----------|------|----------------------|-------------|-------------|
| `Wave` | float64 | `(nT, nCh, nTrl)` | `(nT, nCh)` | Averaged response waveform over N stimulus cycles |

**Pipeline outputs:**

| Output | Shape | Description |
|--------|-------|-------------|
| `wave_avg` | `(nT, nCh)` | Condition-average Axx waveform |
| `wave_trials` | `(nT, nCh, nTrl)` | Single-trial waveforms |
| `wave_filtered` | `(nT, nCh)` | Harmonic-filtered waveform (via iFFT on selected spectral bins) |

**Axx filter sets (reconstruct via inverse FFT on selected bins):**

| Filter label | Bins included |
|-------------|---------------|
| `"All"` | All stimulus harmonics + combinations |
| `"Even"` | Even harmonics + combinations |
| `"Odd"` | Odd harmonics + combinations |
| `"nF1"` | All F1 harmonics (including shared with F2) |
| `"nF1_clean"` | F1 harmonics NOT in F2 |
| `"nF2_clean"` | F2 harmonics NOT in F1 |
| `"F1±nF2"` | F1 + intermod combinations around F1 |
| `"F2±nF1"` | F2 + intermod combinations around F2 |
| `"IM_clean"` | Intermodulation terms only (not F1 or F2 harmonics) |
| `"F2_envelope"` | Envelope of F2 |

#### 2b. Frequency Domain — Axx Spectrum

| Variable | Type | Shape (single-trial) | Shape (avg) | Description |
|----------|------|----------------------|-------------|-------------|
| `Amp` | float64 | `(nFr, nCh, nTrl)` | `(nFr, nCh)` | Amplitude spectrum |
| `Cos` | float64 | `(nFr, nCh, nTrl)` | `(nFr, nCh)` | Cosine (real) spectral components |
| `Sin` | float64 | `(nFr, nCh, nTrl)` | `(nFr, nCh)` | Sine (imaginary) spectral components |
| `SpecPValue` | float64 | — | `(nFr, nCh)` | p-values of spectral amplitudes (avg file only) |
| `SpecStdErr` | float64 | — | `(nFr, nCh)` | Standard errors of spectral amplitudes (avg file only) |
| `Cov` | float64 | — | `(nCh, nCh)` | Channel covariance matrix (avg file only) |

**Frequency axis construction:**
```python
freq_axis = np.arange(nFr) * dFHz  # in Hz; index 0 = DC
f1_amp = Amp[int(i1F1), :, :]      # F1 amplitude, all channels, all trials
f1_harmonics = Amp[[int(n * i1F1) for n in range(1, 4)], :, :]  # harmonics 1–3
```

**Pipeline outputs:**

| Output | Shape | Description |
|--------|-------|-------------|
| `freq_axis` | `(nFr,)` | Frequency values in Hz |
| `amp_avg` | `(nFr, nCh)` | Condition-average amplitude spectrum |
| `amp_at_harmonics` | `(n_harmonics, nCh)` | Amplitude at F1/F2 harmonics |
| `snr_spectrum` | `(nFr, nCh)` | Per-bin SNR (signal vs. neighboring noise bins) |
| `pval_spectrum` | `(nFr, nCh)` | Statistical significance per frequency bin |
| `complex_spectrum` | `(nFr, nCh)` | `Cos + 1j * Sin` — complex representation |

---

### 3. RLS & DFT Data

Both types are exported as tab-delimited `.txt` files with identical column structure. RLS uses recursive least squares; DFT uses discrete Fourier transform applied to trial bins.

**Source files:** `RLS_cNNN.txt`, `DFT_cNNN.txt`

**Key difference from Axx:** Analysis epochs are trial **Bins** (user-defined), not auto-selected stimulus-cycle epochs. `iTrial == 0` rows = trial averages; `iBin == 0` rows = bin averages; both == 0 = full condition average.

**Columns:**

| Column | Type | Description |
|--------|------|-------------|
| `iSess` | str | Session timestamp `yyyymmdd_hhmmss` |
| `iCond` | int | 1-based condition number |
| `iTrial` | int | 1-based trial number (0 = average across trials) |
| `iCh` | str | EEG channel label |
| `iFr` | int | 1-based frequency index |
| `AF` | float | Analysis frequency in Hz |
| `xF1` | float | F1 harmonic component of analysis frequency |
| `xF2` | float | F2 harmonic component of analysis frequency |
| `Harm` | str | Frequency label e.g. `"nF1±mF2"` |
| `iBin` | int | 1-based trial bin number (0 = average across bins) |
| `SweepVal` | float | Swept parameter value (NaN for fixed trials) |
| `Sr` | float | Real part of complex signal |
| `Si` | float | Imaginary part of complex signal |
| `N1r`, `N1i` | float | Complex noise at lower noise frequency |
| `N2r`, `N2i` | float | Complex noise at higher noise frequency |
| `Signal` | float | Signal amplitude = `sqrt(Sr² + Si²)` |
| `Phase` | float | Signal phase = `atan2(Si, Sr)` |
| `Noise` | float | Average scalar noise = `(sqrt(N1r²+N1i²) + sqrt(N2r²+N2i²)) / 2` |
| `StdErr` | float | Standard error of signal amplitude |
| `PVal` | float | p-value (TCirc test; H0: signal amplitude = 0) |
| `SNR` | float | `Signal / mean(Noise across bins)` |
| `LSB`, `RSB` | int | Swept: left/right bin of scoring range |
| `UserSc` | bool | Swept: was regression user-scored |
| `Thresh` | float | Swept: regression threshold in swept param units |
| `ThrBin` | float | Swept: bin index of regression threshold |
| `Slope` | float | Swept: regression slope |
| `ThrInRange` | bool | Swept: threshold within 2 bins of range boundary |
| `MaxSNR` | float | Max SNR across all trial bins |

#### Frequency Domain Outputs — RLS/DFT Pipeline

| Output | Description |
|--------|-------------|
| `signal_complex` | `Sr + 1j * Si` per channel × frequency × trial |
| `noise_scalar` | Scalar noise estimate per channel × frequency × trial |
| `snr` | SNR per channel × frequency |
| `pval` | p-value per channel × frequency |
| `amp_by_harmonic` | Signal amplitude grouped by `Harm` label |
| `condition_avg` | Rows where `iTrial == 0` and `iBin == 0` |
| `trial_avg` | Rows where `iBin == 0`, grouped by trial |
| `sweep_threshold` | `Thresh` per channel for swept conditions |

---

### 4. Run-time Segment Data

**Source files:** `RTSeg_sNNN.mat` — one per recording segment.

**Variables:**

| Variable | Type | Shape | Description |
|----------|------|-------|-------------|
| `SegmentInfo` | struct | `(1,1)` | Session/subject metadata |
| `CndTiming` | struct array | `(nmb_conditions, 1)` | Per-condition trial timing parameters |
| `TimeLine` | struct array | `(nmb_trials, 1)` | Trial sequence with timestamps and responses |
| `ConcurrentTaskData` | struct | `(1,1)` | Behavioral divided-attention task data |

**TimeLine fields per trial:**

| Field | Type | Description |
|-------|------|-------------|
| `cndNmb` | float64 | Condition number |
| `trlNmb` | float64 | Trial number |
| `instanceNmb` | float64 | Instance number |
| `segTimeSec` | float64 | Trial onset time within segment (s) |
| `respString` | str | Subject response string |
| `respTimeSec` | float64 | Response time (s) |
| `stepData` | float64 | `(nmb_core_steps, 4)` — per-step data |

**ConcurrentTaskData — behavioral staircase per probe:**

| Field | Type | Description |
|-------|------|-------------|
| `probeDurationSec` | float64 | Probe display duration (s) |
| `probeValue` | float64 | 1 = target, 2 = null |
| `responseValue` | float64 | 0 = miss, 1 = target response, 2 = null response |
| `respTimeSec` | float64 | Response time (s); = time limit if missed |

#### Outputs — RTSeg Pipeline

| Output | Description |
|--------|-------------|
| `trial_onsets` | Array of trial onset times per condition |
| `response_accuracy` | Hit rate per condition from `responseValue` |
| `reaction_times` | `respTimeSec` per probe, excluding misses |
| `staircase_threshold` | Estimated threshold from staircase (note: `thresholdSec = -1`, must compute manually) |

---

## Python Pipeline Notes

### Loading `.mat` files
```python
import scipy.io as sio
import numpy as np

mat = sio.loadmat('Raw_cXXX_tYYY.mat', squeeze_me=True)
raw = mat['RawTrial'].astype(np.float64)
eeg = (raw + mat['Shift']) * mat['Ampl']
eeg = eeg[:, :int(mat['NmbChanEEG'])]
```

### Loading RLS/DFT `.txt` files
```python
import pandas as pd
df = pd.read_csv('DFT_cNNN.txt', sep='\t')
condition_avg = df[(df['iTrial'] == 0) & (df['iBin'] == 0)]
```

### Axx spectral indexing (0-based in Python)
```python
i1F1 = int(mat['i1F1'])
f1_amp = Amp[i1F1, :, :]          # fundamental F1
f1_h2  = Amp[2 * i1F1, :, :]     # 2nd harmonic F1
```

### Artifact rejection using QA mask
```python
is_epoch_ok = mat['IsEpochOK'].astype(bool)  # (NmbEpochs, nmb_QA_ch)
eeg_epochs = eeg.reshape(int(mat['NmbEpochs']), -1, int(mat['NmbChanEEG']))
clean = eeg_epochs[is_epoch_ok[:, :int(mat['NmbChanEEG'])].all(axis=1)]
```
