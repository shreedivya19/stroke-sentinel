"""Server-side speech pipeline. Audio is converted to 16 kHz mono WAV, features extracted, then ALL audio files are deleted."""
from __future__ import annotations
import os, subprocess, tempfile, threading
from functools import lru_cache
import numpy as np

SR = 16000
N_MFCC = 13
MFCC_FRAMES = 200          # fixed width stored for the CNN (pad/crop)
_lock = threading.Lock()


class AudioError(ValueError):
    pass


def probe_duration(path: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, timeout=20)
    try:
        return float(r.stdout.strip())
    except ValueError:
        raise AudioError("Could not read the audio file. Please re-record.")


def convert_to_wav(src: str, dst: str, max_seconds: float) -> float:
    dur = probe_duration(src)
    if dur > max_seconds:
        raise AudioError(f"Recording is too long ({dur:.0f}s, limit {max_seconds:.0f}s).")
    r = subprocess.run(["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", str(SR), "-vn", dst],
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        raise AudioError("Audio conversion failed. Please re-record.")
    return dur


@lru_cache(maxsize=1)
def _whisper(name: str):
    import whisper  # lazy: heavy
    return whisper.load_model(name)


def transcribe(wav_path: str, model_name: str = "base") -> str:
    with _lock:
        m = _whisper(model_name)
        return m.transcribe(wav_path, fp16=False, language="en")["text"].strip()


def mfcc_features(y: np.ndarray) -> dict:
    import librosa
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)            # (13, T)
    mat = m[:, :MFCC_FRAMES]
    if mat.shape[1] < MFCC_FRAMES:
        mat = np.pad(mat, ((0, 0), (0, MFCC_FRAMES - mat.shape[1])))
    return {"mfcc_mean": m.mean(axis=1).tolist(), "mfcc_std": m.std(axis=1).tolist(),
            "mfcc_matrix": np.round(mat, 3).tolist(), "mfcc_std_mean": float(m.std(axis=1).mean())}


def pitch_features(wav_path: str) -> dict:
    import parselmouth
    pitch = parselmouth.Sound(wav_path).to_pitch(pitch_floor=75, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if f0.size < 5:
        return {"pitch_mean": 0.0, "pitch_std": 0.0}
    return {"pitch_mean": float(f0.mean()), "pitch_std": float(f0.std())}


def pause_ratio(y: np.ndarray) -> float:
    """Fraction of 25 ms frames whose RMS is below 10% of the 95th-percentile RMS."""
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    if rms.size == 0 or np.percentile(rms, 95) < 1e-5:
        return 1.0
    return float(np.mean(rms < 0.1 * np.percentile(rms, 95)))


def speech_rate_wpm(transcript: str, duration_s: float) -> float:
    return float(len(transcript.split()) / max(duration_s, 1e-6) * 60.0)


def analyse(src_path: str, max_seconds: float, whisper_model: str, transcript_override: str | None = None) -> dict:
    """Full pipeline. Deletes every temp audio file in `finally`."""
    import librosa
    from .nlp import fluency_unique_words
    tmpdir = tempfile.mkdtemp(prefix="ss_")
    wav = os.path.join(tmpdir, "a.wav")
    try:
        dur = convert_to_wav(src_path, wav, max_seconds)
        y, _ = librosa.load(wav, sr=SR, mono=True)
        if y.size < SR * 2:
            raise AudioError("Recording is too short. Please speak for at least a few seconds.")
        text = transcript_override if transcript_override is not None else transcribe(wav, whisper_model)
        feats = {"transcript": text, "duration_s": dur,
                 "fluency_unique_words": fluency_unique_words(text),
                 "speech_rate_wpm": speech_rate_wpm(text, dur),
                 "pause_ratio": pause_ratio(y)}
        feats.update(pitch_features(wav))
        feats.update(mfcc_features(y))
        return feats
    finally:
        for p in (wav, src_path):
            try: os.remove(p)
            except OSError: pass
        try: os.rmdir(tmpdir)
        except OSError: pass
