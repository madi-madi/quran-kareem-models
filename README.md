# quran-kareem-models

Speech models downloaded on request by the **القرآن الكريم | Quran Kareem**
app for offline recitation practice (تسميع). Nothing here is used at build
time; the app fetches the files of a release once, checks their SHA-256
against `manifest.json`, and keeps them on the device.

## Quran ASR small, CTC (sherpa-onnx, int8)

Release `ctc-quran-asr-small-v1`, about 37 MB. The model is
[`Abdou/quran-asr-small`](https://huggingface.co/Abdou/quran-asr-small) by
Abdeladim Fadheli (MIT), a Conformer-CTC of 33M parameters trained on Quran
recitation by professionals and ordinary people. It reads the sound in one
pass instead of writing token by token as Whisper does, which makes it much
faster on phones. Its int8 file is published here **unchanged**, at a pinned
revision, after `.github/workflows/ctc-model.yml` checks its license and
decodes the same 22 ayahs as below.

## Whisper base, Arabic Quran (sherpa-onnx, int8)

Used by the app from v0.2.9. Release `whisper-base-ar-quran-v2`, about 82 MB,
made like the tiny model below from
[`tarteel-ai/whisper-base-ar-quran`](https://huggingface.co/tarteel-ai/whisper-base-ar-quran)
(Apache-2.0), with the token embedding quantized and stored once
(`scripts/shrink_embedding.py`; release `v1` stores it twice, 188 MB).

## Whisper tiny, Arabic Quran (sherpa-onnx, int8)

Used by the app up to v0.2.8.

| File | What |
|---|---|
| `whisper-tiny-ar-quran-encoder.int8.onnx` | Whisper encoder |
| `whisper-tiny-ar-quran-decoder.int8.onnx` | Whisper decoder |
| `whisper-tiny-ar-quran-tokens.txt` | Whisper multilingual tokens |
| `silero_vad.onnx` | Voice activity detection (splits speech into segments) |
| `manifest.json` | Sizes, SHA-256, source revision |
| `check_report.txt` | Recognition check on real recitations |

### How it is made

`.github/workflows/whisper-model.yml`, fully automated and reproducible:

1. Downloads [`tarteel-ai/whisper-tiny-ar-quran`](https://huggingface.co/tarteel-ai/whisper-tiny-ar-quran)
   (fails unless its license is Apache-2.0) and records the revision.
2. `scripts/hf_to_openai.py` renames the weights to the openai-whisper format.
   It loads them with `strict=True` and checks that both models give the same
   logits.
3. `scripts/export_whisper.py` exports with sherpa-onnx's exporter (vendored
   unchanged in `scripts/third_party/`) and quantizes to int8.
4. `scripts/check_model.py` decodes 22 ayahs recited by Mishary Alafasy
   (everyayah.com: al-Fatihah, al-Ikhlas, al-Falaq, an-Nas) with the int8
   model and compares the words with the Quran text
   (`tests/expected_ayahs.json`, generated from the app's verified database).
   The build fails under 80% word accuracy.

Run it from **Actions > Whisper model > Run workflow**; tick *publish* to
create the release.

### Licenses

- Model weights: Tarteel AI, `tarteel-ai/whisper-tiny-ar-quran`, Apache License 2.0
  (fine-tuned from OpenAI Whisper tiny, MIT).
- Quran ASR small: Abdeladim Fadheli, `Abdou/quran-asr-small`, MIT
  (training data: EveryAyah; `tarteel-ai/tlog`, CC-BY-4.0; Iqra'Eval).
- Export script: k2-fsa/sherpa-onnx, Apache License 2.0.
- Silero VAD: snakers4/silero-vad, MIT, as distributed by sherpa-onnx.
- `scripts/arabic_normalizer.py`: from the app repository.

### Hosting

The app downloads from this repository's releases, so **the repository must be
public** (release files of a private repository need a GitHub login).
