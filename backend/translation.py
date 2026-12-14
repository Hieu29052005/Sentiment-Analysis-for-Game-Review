"""Vietnamese review translation. All inference runs on this machine."""

import os
import re
import unicodedata
from pathlib import Path
from threading import Lock

# Vietnamese-specific letters and tone marks, plus short common phrases.
# Avoid treating a lone borrowed word such as "café" in English as Vietnamese.
VI_MARK = re.compile(r"[ăđơưạ-ỹ]")
VI_WORD = re.compile(
    r"\b(?:tôi|mình|không|quá|thích|chán|yêu|này|và|khá|trò|rác|vãi|nhàm|"
    r"có|chê|kém|tuy|là|hài|mua game|tro choi|toi (?:rat|thich|khong)|"
    r"game (?:nay|hay|chan|rat|te|do qua|qua te)|do hoa|rat (?:hay|te|chan))\b"
)
SOURCE_LIMIT = 512
CHUNK_LIMIT = 96
OUTPUT_LIMIT = 160
LAG_PHRASE = re.compile(r"\b(?:bị\s+)?giật[\s,/-]+lag\b", re.IGNORECASE)


def normalize_sentence(sentence: str) -> str:
    # In gaming, “giật lag” describes stuttering. The generic translator can
    # misread “giật” as a physical movement and discard the performance issue.
    sentence = LAG_PHRASE.sub("chạy chậm vì lag", sentence.strip())
    # The sentence-level translator handles complete sentences more reliably.
    if sentence and sentence[-1].isalnum():
        sentence += "."
    return sentence[:1].upper() + sentence[1:]


def is_vietnamese(text: str) -> bool:
    folded = unicodedata.normalize("NFC", text.casefold())
    return bool(VI_MARK.search(folded) or VI_WORD.search(folded)
                or folded.strip(" .!?") in {"hay", "vui", "chan qua", "qua hay"})


class TranslationTooLong(ValueError):
    def __init__(self, count: int):
        self.count = count
        super().__init__("Translation input exceeds the source token limit.")


class TranslationUnavailable(RuntimeError):
    pass


class VietnameseTranslator:
    def __init__(self):
        # Imported only on a Vietnamese request, inside the bounded inference pool.
        import ctranslate2
        import sentencepiece

        directory = Path(os.getenv("VI_EN_MODEL_DIR", "translate-vi_en-1_9"))
        self.sp = sentencepiece.SentencePieceProcessor(
            model_file=str(directory / "sentencepiece.model")
        )
        self.engine = ctranslate2.Translator(
            str(directory / "model"), device="cpu", compute_type="int8",
            inter_threads=1, intra_threads=1,
        )

    def translate(self, text: str) -> str:
        # OPUS-MT translates one sentence at a time. Keep all chunks in input order.
        source = unicodedata.normalize("NFC", text).rstrip("\\").strip()
        sentences = re.split(r"(?<=[.!?…])\s+|[\r\n]+", source)
        encoded = self.sp.encode([normalize_sentence(s) for s in sentences if s.strip()], out_type=str)
        count = sum(map(len, encoded))
        if count > SOURCE_LIMIT:
            raise TranslationTooLong(count)
        chunks = []
        for tokens in encoded:
            while len(tokens) > CHUNK_LIMIT:
                end = next((i for i in range(CHUNK_LIMIT, 0, -1)
                            if tokens[i].startswith("▁")), CHUNK_LIMIT)
                chunks.append(tokens[:end])
                tokens = tokens[end:]
            if tokens:
                chunks.append(tokens)

        # Repeated sentences need only one decoding pass per request.
        unique = list(dict.fromkeys(tuple(chunk) for chunk in chunks))
        translations = self.engine.translate_batch(
            [list(tokens) for tokens in unique], beam_size=4, max_batch_size=8, max_input_length=0,
            max_decoding_length=OUTPUT_LIMIT, no_repeat_ngram_size=3,
        )
        lines = {}
        for key, result in zip(unique, translations, strict=True):
            pieces = result.hypotheses[0]
            # Decode target pieces directly. The source SentencePiece vocabulary
            # does not contain every English piece from the shared vocabulary.
            line = "".join(pieces).replace("▁", " ").strip()
            if not line or len(pieces) >= OUTPUT_LIMIT:
                raise TranslationUnavailable("Empty or incomplete translation")
            lines[key] = line
        if not lines:
            raise TranslationUnavailable("Incomplete translation")
        return " ".join(lines[tuple(chunk)] for chunk in chunks)


_translator = None
_load_lock = Lock()


def translate_to_english(text: str) -> str:
    global _translator
    try:
        with _load_lock:
            if _translator is None:
                _translator = VietnameseTranslator()
        return _translator.translate(text)
    except TranslationTooLong:
        raise
    except Exception as exc:
        raise TranslationUnavailable("Vietnamese translation failed") from exc
