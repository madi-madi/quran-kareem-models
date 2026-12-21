"""Arabic text normalization for search and recitation matching.

Produces `text_clean`: letters and single spaces only. The Quran text itself
is never changed; this only derives a search/ASR key from it.

The Dart `ArabicNormalizer` (app/lib/core) must give identical results.
Shared test vectors: tools/tests/normalizer_cases.json.

Rules (CLAUDE.md §6):
- tatweel + small high yeh (ـۧ, e.g. إِبۡرَٰهِـۧمَ, ٱلنَّبِيِّـۧنَ) -> ي: it stands
  for a yeh that is pronounced but not written in full
- strip tashkeel, Quranic annotation marks, superscript/small alef, small
  waw/yeh after a haraka (silah), tatweel, zero-width joiners and
  ayah-number digits
- unify alef forms: أ إ آ ٱ -> ا
- ى -> ي, ة -> ه
- whitespace (incl. no-break space) collapsed to one space, trimmed
"""

from __future__ import annotations

import re

_STRIP = re.compile(
    "["
    "ؐ-ؚ"  # honorifics / small high marks
    "ً-ٟ"  # tashkeel, incl. combining hamza above/below
    "ٰ"  # superscript (dagger) alef
    "ۖ-ۭ"  # Quranic marks, small waw/yeh, rub el hizb, sajdah
    "࣓-ࣿ"  # extended Arabic marks
    "ـ"  # tatweel
    "‌‍"  # zero-width non-joiner / joiner
    "٠-٩"  # Arabic-Indic digits (ayah numbers)
    "۰-۹"  # extended Arabic-Indic digits
    "]"
)

_MAP = str.maketrans(
    {
        "أ": "ا",  # أ
        "إ": "ا",  # إ
        "آ": "ا",  # آ
        "ٱ": "ا",  # ٱ
        "ى": "ي",  # ى -> ي
        "ة": "ه",  # ة -> ه
    }
)

# Verification only: also folds hamza carriers, because QPC and Tanzil encode
# some hamzas differently (e.g. يٕ vs ئ). Never used for stored data.
_HAMZA_FOLD = str.maketrans({"ئ": "ي", "ؤ": "و", "ء": None})


def normalize(text: str) -> str:
    """Return the normalized search key of `text`."""
    text = text.replace("\u0640\u06e7", "\u064a")
    text = _STRIP.sub("", text).translate(_MAP)
    return " ".join(text.split())


def normalize_loose(text: str) -> str:
    """`normalize` plus hamza folding. For cross-source verification only."""
    return normalize(text).translate(_HAMZA_FOLD)
