"""Tests for Sherpa-ONNX wake word parsing, tokenization, and detector wrapper."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app.audio import wake_word
from reachy_mini_conversation_app.audio.wake_word import (
    WakeWordEntry,
    SherpaWakeWordDetector,
    build_keywords_lines,
    normalize_wake_phrase,
    parse_wake_words_spec,
)


class _StubEncoder:
    """Deterministic subword encoder for unit tests."""

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self._mapping = mapping

    def encode_as_pieces(self, text: str) -> list[str]:
        return list(self._mapping.get(text, []))


def test_normalize_wake_phrase_transliterates_umlauts_and_uppercases() -> None:
    """German umlauts and sharp-s transliterate to ASCII uppercase with collapsed whitespace."""
    assert normalize_wake_phrase("  Hey  Reachy ") == "HEY REACHY"
    assert normalize_wake_phrase("Hallo Bübchen, schön groß!") == "HALLO BUEBCHEN, SCHOEN GROSS!"


def test_parse_wake_words_spec_supports_variants_and_overrides() -> None:
    """Comma-separated wake words parse optional per-entry boost scores and thresholds."""
    entries = parse_wake_words_spec("Hey Reachy, Hey Richy :1.8 #0.30, , OK Reachy #0.4")
    assert entries == [
        WakeWordEntry(phrase="Hey Reachy"),
        WakeWordEntry(phrase="Hey Richy", boost_score=1.8, threshold=0.30),
        WakeWordEntry(phrase="OK Reachy", threshold=0.4),
    ]


def test_parse_wake_words_spec_ignores_out_of_range_threshold() -> None:
    """Thresholds outside [0, 1] are ignored without discarding the phrase."""
    entries = parse_wake_words_spec("Hey Reachy #1.5 :2.0")
    assert entries == [WakeWordEntry(phrase="Hey Reachy", boost_score=2.0, threshold=None)]


def test_build_keywords_lines_skips_invalid_variants_and_formats_valid_ones() -> None:
    """Variants with unknown tokens are skipped with a warning while valid variants remain."""
    encoder = _StubEncoder(
        {
            "HEY REACHY": ["▁HE", "Y", "▁RE", "ACH", "Y"],
            "HEY RICHY": ["▁HE", "Y", "▁RI", "CH", "Y"],
            "BAD ???": ["▁BAD", "<unk>"],
        }
    )
    valid_tokens = {"▁HE", "Y", "▁RE", "ACH", "▁RI", "CH", "▁BAD"}
    entries = [
        WakeWordEntry("Hey Reachy"),
        WakeWordEntry("Bad ???"),
        WakeWordEntry("Hey Richy", boost_score=1.8, threshold=0.3),
    ]

    lines = build_keywords_lines(entries, encoder, valid_tokens)
    assert lines == [
        "▁HE Y ▁RE ACH Y",
        "▁HE Y ▁RI CH Y :1.8 #0.3",
    ]


def test_build_keywords_lines_raises_when_zero_valid_variants_remain() -> None:
    """Zero valid wake words raises ValueError so the gate can fail closed."""
    encoder = _StubEncoder({"BAD": ["<unk>"]})
    with pytest.raises(ValueError, match="No valid wake words"):
        build_keywords_lines([WakeWordEntry("Bad")], encoder, {"▁HE"})


def test_sherpa_detector_accepts_audio_and_resets_on_match(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Detector feeds samples to sherpa-onnx, returns matches, and resets the stream."""
    for name in (
        "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
        "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
        "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
        "bpe.model",
    ):
        (tmp_path / name).write_bytes(b"stub")
    (tmp_path / "tokens.txt").write_text("<blk> 0\n<unk> 1\n▁HE 2\nY 3\n", encoding="utf-8")

    fake_sp = MagicMock()
    fake_sp.encode_as_pieces.return_value = ["▁HE", "Y"]
    monkeypatch.setattr(wake_word.spm, "SentencePieceProcessor", lambda: fake_sp)
    monkeypatch.setattr(wake_word, "cached_assets_path", lambda *args: tmp_path)

    fake_stream = MagicMock()
    fake_spotter = MagicMock()
    fake_spotter.create_stream.return_value = fake_stream
    fake_spotter.is_ready.side_effect = [True, False, True, False]
    fake_spotter.get_result.side_effect = ["", "HEY"]
    monkeypatch.setattr(wake_word.sherpa_onnx, "KeywordSpotter", MagicMock(return_value=fake_spotter))

    detector = SherpaWakeWordDetector("Hey", model_dir=tmp_path)
    chunk = np.zeros(512, dtype=np.float32)

    assert detector.accept_audio(chunk, 16000) is None
    assert detector.accept_audio(chunk, 16000) == "HEY"
    fake_spotter.reset_stream.assert_called_once_with(fake_stream)

    detector.reset()
    assert fake_spotter.reset_stream.call_count == 2
