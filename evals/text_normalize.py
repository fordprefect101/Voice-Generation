"""Bring Hindi, Hinglish and English text to one common spoken form.

Speech recognition can write the same Hinglish audio in Devanagari, in Latin
letters, or a mix. The script line can also be in any of the three written
forms. To compare them fairly, both sides go through `fold()`:

1. Remove performance tags: [emphasis], <laugh>, <description="...">, <|speaker:0|>.
2. Convert Devanagari to Latin letters with a simple sound-based mapper that
   drops the silent final "a" Hindi speakers do not pronounce (गाँव -> gaanv).
3. Fold spelling variation that does not change the sound much:
   long/short vowels, aspirated consonants, doubled letters, c/k/q, w/v, z/j.

The result is not a spelling anyone would write. It is a key for comparison.
"""
from __future__ import annotations

import re
import unicodedata

# --- Devanagari -> Latin -----------------------------------------------------

_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
}
_NUKTA = "़"
_VIRAMA = "्"
_ANUSVARA = {"ं": "n", "ँ": "n", "ः": "h"}
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))


def has_latin(text: str) -> bool:
    return bool(_LATIN.search(text))


def _units(word: str) -> list[list[str]]:
    """Split a Devanagari word into [consonant, vowel, kind] units.

    kind is "schwa" for an inherent vowel, "vowel" for a written one,
    "none" for a consonant with virama, "other" for marks and symbols.
    """
    word = unicodedata.normalize("NFC", word)
    units: list[list[str]] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if i + 1 < n and word[i + 1] == _NUKTA and ch + _NUKTA in _CONSONANTS:
            ch = ch + _NUKTA
            i += 1
        nxt = word[i + 1] if i + 1 < n else ""
        if ch in _CONSONANTS:
            c = _CONSONANTS[ch]
            if nxt in _MATRAS:
                units.append([c, _MATRAS[nxt], "vowel"])
                i += 2
            elif nxt == _VIRAMA:
                units.append([c, "", "none"])
                i += 2
            else:
                units.append([c, "a", "schwa"])
                i += 1
            continue
        if ch in _VOWELS:
            units.append(["", _VOWELS[ch], "vowel"])
        elif ch in _ANUSVARA:
            units.append(["", _ANUSVARA[ch], "other"])
        elif ch not in (_NUKTA, _VIRAMA):
            units.append(["", ch, "other"])
        i += 1
    return units


def _translit_word(word: str) -> str:
    units = _units(word)
    cons = [k for k, u in enumerate(units) if u[0]]
    # Silent "a" at word end.
    if cons and units[cons[-1]][2] == "schwa" and cons[-1] == len(units) - 1:
        units[cons[-1]][1] = ""
        units[cons[-1]][2] = "none"
    # Silent "a" in the middle: V C _a C V  (scan right to left).
    for k in range(len(units) - 2, 0, -1):
        u = units[k]
        if u[2] != "schwa":
            continue
        prev, nxt = units[k - 1], units[k + 1]
        if prev[2] in ("vowel", "schwa") and nxt[0] and nxt[2] in ("vowel", "schwa"):
            u[1] = ""
            u[2] = "none"
    return "".join(c + v for c, v, _ in units)


def devanagari_to_latin(text: str) -> str:
    text = text.translate(_DIGITS)
    return re.sub(r"[ऀ-ॿ]+", lambda m: _translit_word(m.group(0)), text)


# --- Tags ----------------------------------------------------------------------

_TAGS = re.compile(r"\[[^\[\]]*\]|<\|[^|]*\|>|<[^<>]*>")


def strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _TAGS.sub(" ", text)).strip()


# --- Folding -------------------------------------------------------------------

_FOLD_RULES: list[tuple[str, str]] = [
    (r"x", "ks"),
    (r"q", "k"),
    (r"ck", "k"),
    (r"c(?=[eiy])", "s"),
    (r"c", "k"),
    (r"ph", "f"),
    (r"w", "v"),
    (r"z", "j"),
    (r"y(?=[^aeiou]|$)", "i"),
    # Aspiration: kh->k, dh->d, ... (keep plain h at word start and between vowels).
    (r"(?<=[bcdgjkprst])h", ""),
    # Vowel classes.
    (r"aa+", "a"),
    (r"ee+|ii+|ie|ea", "i"),
    (r"oo+|uu+|ou", "u"),
    (r"ai|ay|ae|ei", "e"),
    (r"au|aw", "o"),
]


def fold(text: str) -> str:
    """Comparison key: tags removed, Devanagari transliterated, spelling folded."""
    t = strip_tags(text)
    t = t.replace("%", " percent ").replace("&", " and ")
    t = devanagari_to_latin(t)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    for pat, rep in _FOLD_RULES:
        t = re.sub(pat, rep, t)
    t = re.sub(r"(.)\1+", r"\1", t)  # doubled letters
    return re.sub(r"\s+", " ", t).strip()


# Number words in folded form (English, Hindi and Spanish), so numbers can be
# left out of the clarity comparison on both sides.
_NUMBER_WORDS_RAW = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
    "eighty ninety hundred thousand million "
    "एक दो तीन चार पाँच पांच छह छः सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह "
    "अठारह उन्नीस बीस तीस चालीस पचास साठ सत्तर अस्सी नब्बे सौ हज़ार हजार लाख करोड़ "
    "नाइंटीन नाइंटी एटी सेवंटी "
    "uno dos tres cuatro cinco seis siete ocho nueve diez veinte treinta cuarenta cincuenta "
    "cien ciento mil"
)
_NUMBER_WORDS: set[str] = set()


def drop_numbers(folded: str) -> str:
    """Remove digits and number words from text already passed through fold()."""
    if not _NUMBER_WORDS:
        _NUMBER_WORDS.update(fold(w) for w in _NUMBER_WORDS_RAW.split())
        _NUMBER_WORDS.discard("ek")   # "एक और" (one more) is ordinary speech; keep it
    words = []
    for w in folded.split():
        parts = [p for p in re.split(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", w) if p]
        for p in parts:
            if p.isdigit() or p in _NUMBER_WORDS:
                continue
            words.append(p)
    return " ".join(words)


def word_count(text: str) -> int:
    return len(strip_tags(text).split())
