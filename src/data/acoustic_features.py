"""Handcrafted acoustic features (Type 1) for PROCESS-2 and DementiaNet.

WHY THIS FILE EXISTS
--------------------
The proposal names two *different* acoustic branches and they are easy to mix up:

  Type 1  handcrafted acoustic features   <- THIS FILE
          Numbers a phonetician could name: F0, intensity, spectral shape,
          voice quality, voiced/unvoiced timing.  Interpretable; you can tell
          the supervisor *why* a model fired.

  Type 2  self-supervised embeddings      <- notebooks/1_ctc_and_wavlm.ipynb
          A frozen WavLM/wav2vec2 encoder turns the waveform into a learned
          vector.  Richer, but not interpretable.

They are complementary, not alternatives, and the fusion study should be able
to ablate one against the other -- so they are extracted by separate modules
into separate tables with the same (speaker_id, task) key.

DESIGN RULES (these come from docs/1_data_standard.md and are not negotiable)
-----------------------------------------------------------------------
* The waveform is read exactly as stored and never written back.
* NO silence trimming, NO VAD cropping, NO denoising, NO loudness
  normalisation, NO resampling.  Silence is the signal in this project; a
  pipeline that removes it destroys the thing we are trying to measure.
* Every feature is computed per *recording* (speaker_id x task).  Aggregation
  to participant level happens later, in build_dataset.py, so that the choice
  of aggregation stays a visible decision rather than a buried one.
* Feature names carry their family as a prefix so feature_manifest can group
  them for ablations.

WHY eGeMAPS-*like* AND NOT eGeMAPS ITSELF
-----------------------------------------
openSMILE/eGeMAPS is the standard set in this literature, but it is an extra
binary dependency that the other three datasets' owners would also have to
install, on three different machines.  Everything below is computed with
librosa + numpy, which the team already has, and covers the same families
(F0, loudness, spectral, voice quality, temporal).  If openSMILE is added
later it slots in as an extra family; nothing here has to change.

A NOTE ON JITTER AND SHIMMER
----------------------------
True jitter/shimmer need a glottal-cycle-accurate pitch tracker (Praat's
algorithm).  What is computed here is the frame-to-frame relative variation of
F0 and of RMS amplitude.  That is a *proxy*, it is labelled as one
(`voiceq_f0_ppq_proxy`, `voiceq_amp_apq_proxy`), and it must not be reported as
jitter/shimmer in the paper.  If the supervisor wants real jitter/shimmer,
install praat-parselmouth and add a family; do not quietly rename these.
"""
from __future__ import annotations

import warnings

import numpy as np

# librosa is imported lazily inside the functions so that importing this module
# (e.g. to read FEATURE_FAMILIES) stays cheap.

SR_EXPECTED = 16_000
FRAME_LENGTH = 1024          # 64 ms at 16 kHz
HOP_LENGTH = 320             # 20 ms at 16 kHz -> 50 frames/second
F0_MIN, F0_MAX = 60.0, 400.0  # covers adult male and female speakers

#: Amplitude below which a frame is called "near-silent".  This is a
#: DIAGNOSTIC threshold, not voice-activity detection, and it never causes a
#: sample to be dropped.  See docs/1_data_standard.md.
SILENCE_RMS_DB = -45.0


def _safe_stats(values, prefix, extra_percentiles=True):
    """Mean/std/percentile summary of a frame-level contour.

    Returns NaN (not 0.0) when a contour is empty.  NaN means "not measurable
    here"; 0.0 would be a measurement.  Collapsing the two is how silent files
    end up looking like very quiet speech.
    """
    out = {}
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        keys = ["mean", "std", "min", "max"] + (["p20", "p50", "p80", "range"]
                                                if extra_percentiles else [])
        return {f"{prefix}_{k}": np.nan for k in keys}
    out[f"{prefix}_mean"] = float(np.mean(v))
    out[f"{prefix}_std"] = float(np.std(v))
    out[f"{prefix}_min"] = float(np.min(v))
    out[f"{prefix}_max"] = float(np.max(v))
    if extra_percentiles:
        out[f"{prefix}_p20"] = float(np.percentile(v, 20))
        out[f"{prefix}_p50"] = float(np.percentile(v, 50))
        out[f"{prefix}_p80"] = float(np.percentile(v, 80))
        out[f"{prefix}_range"] = float(np.percentile(v, 80) - np.percentile(v, 20))
    return out


def _relative_variation(values):
    """Mean |x[i+1]-x[i]| / mean(x) -- the jitter/shimmer *proxy*.

    Scale-free, so it is comparable across recordings made at different
    microphone gains.  Named `_proxy` everywhere it surfaces.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 3:
        return np.nan
    denom = float(np.mean(v))
    if denom <= 0:
        return np.nan
    return float(np.mean(np.abs(np.diff(v))) / denom)


def extract(y, sr, task=None):
    """Acoustic features for ONE recording.

    Parameters
    ----------
    y : 1-D float32 waveform, exactly as decoded from the source file.
    sr : sample rate.  Must already be 16 kHz -- this function refuses to
         resample, because resampling is a preprocessing decision and the
         standard says it does not happen silently.
    task : 'CTD' | 'PFT' | 'SFT' | None.  When given, every key is prefixed
           with it, matching transcript_features.extract().

    Returns
    -------
    dict of feature name -> float
    """
    import librosa

    if sr != SR_EXPECTED:
        raise ValueError(
            f"Expected {SR_EXPECTED} Hz but got {sr} Hz. The standard forbids "
            "silent resampling; fix the source file or change the standard."
        )

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:                       # mono is guaranteed by the inventory,
        y = y.mean(axis=1)               # but never let a stereo file through
    duration_s = len(y) / float(sr)

    f = {"duration_s": float(duration_s)}

    # ---------------------------------------------------------------- energy
    # RMS per frame -> dB.  This is "loudness contour": how the speaker's
    # effort moves across the task.  Flat intensity is itself a clinical sign.
    rms = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH,
                              hop_length=HOP_LENGTH)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    f.update(_safe_stats(rms_db, "energy_rmsdb"))
    f["energy_rms_mean"] = float(np.mean(rms))

    # Near-silent frames.  DIAGNOSTIC ONLY -- nothing is removed.  This is the
    # acoustic counterpart of the transcript's pause annotations, and unlike
    # them it is produced the same way for every recording, which is exactly
    # why it is not vulnerable to the transcription-protocol confound (see
    # docs/3_confound_report.md).
    silent = rms_db < SILENCE_RMS_DB
    f["timing_silence_frame_ratio"] = float(np.mean(silent)) if silent.size else np.nan
    runs = _runs_of_true(silent)
    frame_s = HOP_LENGTH / float(sr)
    run_s = np.asarray(runs, dtype=np.float64) * frame_s
    f["timing_silence_run_count"] = float(len(run_s))
    f["timing_silence_run_max_s"] = float(run_s.max()) if run_s.size else 0.0
    f["timing_silence_run_mean_s"] = float(run_s.mean()) if run_s.size else 0.0
    # Runs long enough to be the pause the transcriber would have written down.
    # 1 s / 3 s are the project-wide thresholds from docs/1_data_standard.md.
    f["timing_silence_runs_ge_1s"] = float(np.sum(run_s >= 1.0))
    f["timing_silence_runs_ge_3s"] = float(np.sum(run_s >= 3.0))
    f["timing_voiced_time_ratio"] = float(1.0 - np.mean(silent)) if silent.size else np.nan

    # ------------------------------------------------------------------- F0
    # pYIN gives a voicing probability as well as a pitch, so unvoiced frames
    # can be excluded from the pitch statistics instead of polluting them.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y, fmin=F0_MIN, fmax=F0_MAX, sr=sr,
            frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    f0_voiced = f0[np.isfinite(f0)]
    f.update(_safe_stats(f0_voiced, "f0_hz"))
    # Semitone scale as well: perceptually linear, and comparable between a
    # low-pitched and a high-pitched speaker in a way that raw Hz is not.
    if f0_voiced.size:
        semitones = 12.0 * np.log2(f0_voiced / 100.0)
        f.update(_safe_stats(semitones, "f0_semitone", extra_percentiles=False))
    else:
        f.update(_safe_stats([], "f0_semitone", extra_percentiles=False))
    f["f0_voiced_frame_ratio"] = (float(np.mean(voiced_flag))
                                  if voiced_flag.size else np.nan)
    f["f0_voiced_prob_mean"] = (float(np.nanmean(voiced_prob))
                                if voiced_prob.size else np.nan)

    # ------------------------------------------------------- voice quality
    f["voiceq_f0_ppq_proxy"] = _relative_variation(f0_voiced)
    f["voiceq_amp_apq_proxy"] = _relative_variation(rms[rms > 0])
    # Harmonic-to-noise ratio via HPSS: breathy / hoarse voices sit lower.
    harm, perc = librosa.effects.hpss(y)
    h_e = float(np.sum(harm.astype(np.float64) ** 2))
    p_e = float(np.sum(perc.astype(np.float64) ** 2))
    f["voiceq_hnr_db_proxy"] = (10.0 * np.log10(h_e / p_e)
                                if p_e > 0 and h_e > 0 else np.nan)

    # ---------------------------------------------------------- spectral
    S = np.abs(librosa.stft(y, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH))
    f.update(_safe_stats(librosa.feature.spectral_centroid(S=S, sr=sr)[0],
                         "spec_centroid", extra_percentiles=False))
    f.update(_safe_stats(librosa.feature.spectral_bandwidth(S=S, sr=sr)[0],
                         "spec_bandwidth", extra_percentiles=False))
    f.update(_safe_stats(librosa.feature.spectral_rolloff(S=S, sr=sr,
                                                          roll_percent=0.85)[0],
                         "spec_rolloff85", extra_percentiles=False))
    f.update(_safe_stats(librosa.feature.spectral_flatness(S=S)[0],
                         "spec_flatness", extra_percentiles=False))
    f.update(_safe_stats(_zero_crossing_rate(y), "spec_zcr",
                         extra_percentiles=False))

    # -------------------------------------------------------------- MFCC
    # Mean + std of 13 coefficients: a compact description of vocal-tract
    # shape and how much it moves.  Deltas are deliberately left out -- they
    # double the width for little gain at this sample size (n=400).
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13,
                                n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)
    for i in range(mfcc.shape[0]):
        f[f"mfcc_{i:02d}_mean"] = float(np.mean(mfcc[i]))
        f[f"mfcc_{i:02d}_std"] = float(np.std(mfcc[i]))

    if task:
        return {f"{task}_{k}": v for k, v in f.items()}
    return f


def _zero_crossing_rate(y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH):
    """Per-frame zero-crossing rate, in plain numpy.

    librosa.feature.zero_crossing_rate segfaults on this machine's
    librosa 1.0.0 / numpy 1.26 combination, so the framing is done here
    instead.  Same definition: the fraction of adjacent sample pairs in the
    frame whose sign differs.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.size < frame_length:
        return np.asarray([float(np.mean(np.abs(np.diff(np.signbit(y))))) ] if y.size > 1 else [])
    n_frames = 1 + (y.size - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    frames = y[idx]
    return np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1).astype(np.float64)


def _runs_of_true(mask):
    """Lengths, in frames, of every consecutive run of True in a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return []
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return (idx[1::2] - idx[0::2]).tolist()


#: Which family each bare (un-prefixed) feature name belongs to.  Used by
#: build_dataset.py to write the manifest, and by the ablation study to switch
#: whole branches on and off.
FEATURE_FAMILIES = {
    "acoustic_f0": ("f0_",),
    "acoustic_energy": ("energy_",),
    "acoustic_voice_quality": ("voiceq_",),
    "acoustic_spectral": ("spec_",),
    "acoustic_mfcc": ("mfcc_",),
    "acoustic_timing": ("timing_", "duration_s"),
}


def family_of(name):
    bare = name.split("_", 1)[1] if name[:4] in ("CTD_", "PFT_", "SFT_") else name
    for fam, prefixes in FEATURE_FAMILIES.items():
        if any(bare.startswith(p) for p in prefixes):
            return fam
    return "acoustic_other"
