#!/usr/bin/env python3
"""Decodes real recitations with the exported model (int8, as shipped) and
checks the words against the Quran text in tests/expected_ayahs.json.

Usage: check_model.py MODEL_PREFIX AUDIO_DIR          Whisper
       check_model.py --ctc MODEL TOKENS AUDIO_DIR   CTC (zipformer CTC in sherpa-onnx)
AUDIO_DIR holds SSSAAA.wav files (16 kHz mono).

A recognized word matches an expected word when their normalized forms are
at least 80% similar (Levenshtein), as in the app's aligner. A word with a
dagger alef also matches its spoken spelling (مَٰلِكِ: ملك or مالك).
"""

import json
import re
import sys
import time
from pathlib import Path

import sherpa_onnx
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arabic_normalizer import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DAGGER_SPOKEN = re.compile("(?<!\u0649)\u0670")
MIN_WORD_ACCURACY = 0.80  # whole test set


MAX_TOKENS_PER_SECOND = 12


def similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return 1 - prev[-1] / max(len(a), len(b))


def keys(word: str) -> list[str]:
    k = normalize(word).replace(" ", "")
    spoken = normalize(DAGGER_SPOKEN.sub("\u0627", word)).replace(" ", "")
    return [k] if spoken == k else [k, spoken]


def matched_words(expected: list[str], heard: list[str]) -> int:
    """Longest common subsequence with fuzzy word equality."""
    exp = [keys(w) for w in expected]
    n, m = len(exp), len(heard)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            ok = any(similarity(heard[j], k) >= 0.8 for k in exp[i])
            dp[i + 1][j + 1] = dp[i][j] + 1 if ok else max(dp[i][j + 1], dp[i + 1][j])
    return dp[n][m]


def main() -> None:
    ctc = sys.argv[1] == "--ctc"
    audio_dir = Path(sys.argv[-1])
    if ctc:
        rec = sherpa_onnx.OfflineRecognizer.from_zipformer_ctc(
            model=sys.argv[2], tokens=sys.argv[3], num_threads=2
        )
    else:
        prefix = sys.argv[1]
        rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=f"{prefix}-encoder.int8.onnx",
            decoder=f"{prefix}-decoder.int8.onnx",
            tokens=f"{prefix}-tokens.txt",
            language="ar",
            task="transcribe",
            num_threads=2,
        )
    data = json.loads((ROOT / "tests" / "expected_ayahs.json").read_text("utf-8"))
    total = hit = 0
    report = []
    for a in data["ayahs"]:
        wav = audio_dir / f"{a['surah']:03d}{a['ayah']:03d}.wav"
        samples, rate = sf.read(wav, dtype="float32")
        stream = rec.create_stream()
        # sherpa-onnx stops at 6 tokens per second of audio by default; vowelled
        # Arabic needs more, or short ayahs lose their last word. The app sets
        # the same value (app/lib/features/recitation/domain/whisper_engine.dart).
        if not ctc:
            stream.set_option("max_tokens_per_second", str(MAX_TOKENS_PER_SECOND))
        stream.accept_waveform(rate, samples)
        t = time.time()
        rec.decode_stream(stream)
        took = time.time() - t
        text = stream.result.text.replace("\u2581", " ").strip()
        heard = normalize(text).split()
        ok = matched_words(a["words"], heard)
        total += len(a["words"])
        hit += ok
        line = f"{a['surah']}:{a['ayah']}  {ok}/{len(a['words'])}  {took:.2f}s  {text}"
        report.append(line)
        print(line, flush=True)
    accuracy = hit / total
    summary = f"word accuracy {hit}/{total} = {accuracy:.1%}"
    print(summary)
    (Path.cwd() / "check_report.txt").write_text(
        "\n".join(report + [summary]) + "\n", "utf-8"
    )
    if accuracy < MIN_WORD_ACCURACY:
        raise SystemExit(f"FAILED: {summary} < {MIN_WORD_ACCURACY:.0%}")


if __name__ == "__main__":
    main()
