# Listens to the default microphone and scores the last 5 s every 2 s with the saved penguin model.
import sys, queue, time
from pathlib import Path
import numpy as np, sounddevice as sd, joblib, yaml
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features.mel_spectogram_generator import MelSpectrogramGen
from window_features import clip_features      # the same function the notebook uses

cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
SR, WIN, HOP = cfg["shared"]["sr"], cfg["shared"]["window_size"], cfg["audio_config"]["hop_size"]
MIC_SR = 48000        # recording rate; each window is resampled to SR (24 kHz)
THRESHOLD = 0.0       # SVM boundary: above = penguin

saved = joblib.load(ROOT / "test" / "models" / "linear_svm_penguin.joblib")   # saved model file
model = saved["model"]
assert saved["sr"] == SR and saved["window_size"] == WIN, "config differs from the saved model"
mel = MelSpectrogramGen.from_config()

q = queue.Queue()
def on_audio(indata, frames, t, status):
    """Called by sounddevice in the background for every ~0.1 s block; hands it to the main loop."""
    if status: print(status, file=sys.stderr)
    q.put(indata[:, 0].copy())

win_mic, hop_mic = int(WIN * MIC_SR), int(HOP * MIC_SR)
buf, since = np.zeros(0, np.float32), 0

with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32",
                    blocksize=MIC_SR // 10, callback=on_audio):
    print("Listening... Ctrl+C to stop")
    try:
        while True:
            block = q.get()
            buf = np.concatenate([buf, block])[-win_mic:]   # keep only the last 5 s
            since += len(block)
            if len(buf) < win_mic or since < hop_mic:
                continue
            since = 0
            # Resample the whole window at once (not block by block, which leaves clicks at the joins)
            w = np.ascontiguousarray(resample_poly(buf, SR, MIC_SR)[: int(WIN * SR)], dtype=np.float32)
            feats = clip_features(mel.generate_mel_spectrogram(mel.bandpass_filter(w)))
            z = model.named_steps["standardscaler"].transform(feats[None, :])[0]
            print(f"   largest feature deviation: {np.abs(z).max():.1f} std  (feature #{np.abs(z).argmax()})")
            score = model.decision_function(feats[None, :])[0]
            level = 20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-12)
            print(f"{time.strftime('%H:%M:%S')}  score {score:+.2f}  "
                  f"{'PENGUIN' if score > THRESHOLD else '-      '}  level {level:5.0f} dBFS")
    except KeyboardInterrupt:
        print("stopped")