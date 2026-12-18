import re
import hashlib
import logging
import tarfile
from typing import Protocol
from pathlib import Path
from tempfile import NamedTemporaryFile
from dataclasses import dataclass

import httpx
import numpy as np
import sherpa_onnx
import sentencepiece as spm
from numpy.typing import NDArray
from huggingface_hub import cached_assets_path


logger = logging.getLogger(__name__)

_MODEL_ARCHIVE_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
_MODEL_REVISION = "gigaspeech-3.3M-2024-01-01"
_MODEL_DOWNLOAD_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{_MODEL_ARCHIVE_NAME}"
_MODEL_ARCHIVE_SHA256 = "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"

_ENCODER_FILENAME = "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
_DECODER_FILENAME = "decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
_JOINER_FILENAME = "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
_TOKENS_FILENAME = "tokens.txt"
_BPE_MODEL_FILENAME = "bpe.model"

_REQUIRED_MODEL_FILES = (
    _ENCODER_FILENAME,
    _DECODER_FILENAME,
    _JOINER_FILENAME,
    _TOKENS_FILENAME,
    _BPE_MODEL_FILENAME,
)

_UMLAUT_TRANSLATION = str.maketrans(
    {
        "ä": "ae",
        "Ä": "AE",
        "ö": "oe",
        "Ö": "OE",
        "ü": "ue",
        "Ü": "UE",
        "ß": "ss",
    }
)
_BOOST_PATTERN = re.compile(r"^:([0-9]+(?:\.[0-9]+)?)$")
_THRESHOLD_PATTERN = re.compile(r"^#([0-9]+(?:\.[0-9]+)?)$")


@dataclass(frozen=True)
class WakeWordEntry:
    """One configured wake word phrase with optional Sherpa-ONNX tuning overrides."""

    phrase: str
    boost_score: float | None = None
    threshold: float | None = None


class PieceEncoder(Protocol):
    """Minimal SentencePiece interface needed to tokenize wake phrases."""

    def encode_as_pieces(self, text: str, /) -> list[str]:
        """Split ``text`` into subword pieces."""
        ...


def normalize_wake_phrase(phrase: str) -> str:
    """Normalize a wake phrase to ASCII uppercase for the English BPE KWS model."""
    normalized = phrase.translate(_UMLAUT_TRANSLATION)
    return " ".join(normalized.split()).upper()


def parse_wake_words_spec(raw: str) -> list[WakeWordEntry]:
    """Parse a comma-separated wake word list with optional ``:score`` and ``#threshold`` tokens."""
    entries: list[WakeWordEntry] = []
    for item in raw.split(","):
        parts = item.strip().split()
        if not parts:
            continue
        boost_score: float | None = None
        threshold: float | None = None
        phrase_parts: list[str] = []
        for token in parts:
            boost_match = _BOOST_PATTERN.match(token)
            if boost_match is not None:
                boost_score = float(boost_match.group(1))
                continue
            threshold_match = _THRESHOLD_PATTERN.match(token)
            if threshold_match is not None:
                parsed_threshold = float(threshold_match.group(1))
                if 0.0 <= parsed_threshold <= 1.0:
                    threshold = parsed_threshold
                else:
                    logger.warning("Ignoring out-of-range wake word threshold %r in %r", token, item.strip())
                continue
            phrase_parts.append(token)
        phrase = " ".join(phrase_parts).strip()
        if not phrase:
            logger.warning("Ignoring empty wake word entry: %r", item)
            continue
        entries.append(WakeWordEntry(phrase=phrase, boost_score=boost_score, threshold=threshold))
    return entries


def load_valid_tokens(tokens_path: Path) -> set[str]:
    """Read the token vocabulary from a Sherpa-ONNX ``tokens.txt`` file."""
    tokens: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            tokens.add(parts[0])
    tokens.discard("<unk>")
    return tokens


def build_keywords_lines(
    entries: list[WakeWordEntry],
    encoder: PieceEncoder,
    valid_tokens: set[str],
) -> list[str]:
    """Tokenize wake word entries into Sherpa-ONNX ``keywords.txt`` lines."""
    lines: list[str] = []
    for entry in entries:
        normalized = normalize_wake_phrase(entry.phrase)
        if not normalized:
            logger.warning("Skipping wake word %r: empty after normalization", entry.phrase)
            continue
        pieces = encoder.encode_as_pieces(normalized)
        invalid = [piece for piece in pieces if piece not in valid_tokens]
        if not pieces or invalid:
            logger.warning(
                "Skipping wake word %r (normalized %r): unsupported BPE token(s) %s",
                entry.phrase,
                normalized,
                invalid or ["<empty>"],
            )
            continue
        parts = list(pieces)
        if entry.boost_score is not None:
            parts.append(f":{entry.boost_score:g}")
        if entry.threshold is not None:
            parts.append(f"#{entry.threshold:g}")
        lines.append(" ".join(parts))

    if not lines:
        raise ValueError("No valid wake words could be tokenized for the KWS model")
    return lines


def ensure_kws_model_dir(model_dir: Path | None = None) -> Path:
    """Return a directory containing all required KWS model files, downloading if needed."""
    if model_dir is not None:
        missing = [name for name in _REQUIRED_MODEL_FILES if not (model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Custom KWS model directory {model_dir} is missing: {', '.join(missing)}")
        return model_dir

    cache_dir = cached_assets_path("reachy_mini_conversation_app", "sherpa-onnx-kws", _MODEL_REVISION)
    if all((cache_dir / name).is_file() for name in _REQUIRED_MODEL_FILES):
        return cache_dir

    logger.info("Downloading Sherpa-ONNX KWS model archive: %s", _MODEL_ARCHIVE_NAME)
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        response = client.get(_MODEL_DOWNLOAD_URL)
        response.raise_for_status()
        archive_bytes = response.content

    actual_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    if actual_sha256 != _MODEL_ARCHIVE_SHA256:
        raise ValueError(
            f"Downloaded KWS archive failed checksum verification: expected {_MODEL_ARCHIVE_SHA256}, got {actual_sha256}"
        )

    archive_tmp = NamedTemporaryFile(dir=cache_dir, suffix=".tar.bz2", delete=False)
    archive_path = Path(archive_tmp.name)
    try:
        with archive_tmp:
            archive_tmp.write(archive_bytes)

        extracted: set[str] = set()
        with tarfile.open(archive_path, mode="r:bz2") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                filename = Path(member.name).name
                if filename not in _REQUIRED_MODEL_FILES:
                    continue
                file_obj = tar.extractfile(member)
                if file_obj is None:
                    continue
                dest = cache_dir / filename
                part = NamedTemporaryFile(dir=cache_dir, delete=False)
                part_path = Path(part.name)
                try:
                    with part, file_obj:
                        part.write(file_obj.read())
                    part_path.replace(dest)
                    extracted.add(filename)
                finally:
                    part_path.unlink(missing_ok=True)

        missing = [name for name in _REQUIRED_MODEL_FILES if name not in extracted]
        if missing:
            raise ValueError(f"KWS archive did not contain required files: {', '.join(missing)}")
    finally:
        archive_path.unlink(missing_ok=True)

    return cache_dir


class SherpaWakeWordDetector:
    """Streaming open-vocabulary wake word detector backed by Sherpa-ONNX."""

    SAMPLE_RATE = 16000

    def __init__(
        self,
        wake_words: str,
        *,
        keywords_score: float = 1.5,
        keywords_threshold: float = 0.25,
        model_dir: Path | None = None,
        num_threads: int = 1,
    ) -> None:
        """Load the Sherpa-ONNX KWS model and compile configured wake words."""
        entries = parse_wake_words_spec(wake_words)
        if not entries:
            raise ValueError("WAKE_WORDS must contain at least one wake word")

        resolved_dir = ensure_kws_model_dir(model_dir)
        tokens_path = resolved_dir / _TOKENS_FILENAME
        bpe_path = resolved_dir / _BPE_MODEL_FILENAME

        sp_processor = spm.SentencePieceProcessor()
        sp_processor.load(str(bpe_path))
        valid_tokens = load_valid_tokens(tokens_path)
        keyword_lines = build_keywords_lines(entries, sp_processor, valid_tokens)

        keywords_content = "\n".join(keyword_lines) + "\n"
        keywords_hash = hashlib.sha256(keywords_content.encode("utf-8")).hexdigest()[:16]
        keywords_cache_dir = cached_assets_path("reachy_mini_conversation_app", "sherpa-onnx-kws", "keywords")
        keywords_file = keywords_cache_dir / f"keywords-{keywords_hash}.txt"
        if not keywords_file.is_file():
            tmp = NamedTemporaryFile(dir=keywords_cache_dir, mode="w", encoding="utf-8", delete=False)
            tmp_path = Path(tmp.name)
            try:
                with tmp:
                    tmp.write(keywords_content)
                tmp_path.replace(keywords_file)
            finally:
                tmp_path.unlink(missing_ok=True)

        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens_path),
            encoder=str(resolved_dir / _ENCODER_FILENAME),
            decoder=str(resolved_dir / _DECODER_FILENAME),
            joiner=str(resolved_dir / _JOINER_FILENAME),
            num_threads=num_threads,
            sample_rate=float(self.SAMPLE_RATE),
            keywords_score=keywords_score,
            keywords_threshold=keywords_threshold,
            keywords_file=str(keywords_file),
            provider="cpu",
        )
        self._stream = self._spotter.create_stream()
        self.active_keywords_count = len(keyword_lines)
        logger.info(
            "Sherpa-ONNX wake word detector ready with %d variant(s) (score=%.2f, threshold=%.2f)",
            self.active_keywords_count,
            keywords_score,
            keywords_threshold,
        )

    def accept_audio(self, samples_float32: NDArray[np.float32], sample_rate: int = SAMPLE_RATE) -> str | None:
        """Feed 16 kHz float32 mono samples and return the matched keyword, or None."""
        if sample_rate != self.SAMPLE_RATE:
            raise ValueError(f"SherpaWakeWordDetector requires {self.SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
        if samples_float32.size == 0:
            return None

        self._stream.accept_waveform(self.SAMPLE_RATE, samples_float32.reshape(-1))
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            result = str(self._spotter.get_result(self._stream)).strip()
            if result:
                self._spotter.reset_stream(self._stream)
                return result
        return None

    def reset(self) -> None:
        """Clear accumulated acoustic state from the active KWS stream."""
        self._spotter.reset_stream(self._stream)
