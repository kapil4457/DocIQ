"""Tiered OCR: a real local OCR engine first, VLM escalation on poor output.

Industry-standard shape:
  Tier 1 — Tesseract (local, free, milliseconds per page) absorbs scanned
           pages whose content is ordinary text.
  Tier 2 — the VLM (vision model) escalates only when OCR output looks poor
           (too little text, or mostly non-textual characters) — the cases
           where classical OCR fails: handwriting, stamps, complex layouts.

This replaces the previous VLM-as-OCR behavior, which billed every scanned
page at full VLM rates (uncapped per document) for what a local engine does
for free. The VLM remains the right tool for vision_review (charts, figures,
stamps) — that path is unchanged.

Graceful degradation: when pytesseract or the tesseract binary is not
installed, `build_ocr_processor` returns None and the caller falls back to
the VLM-only behavior (identical to today).
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Callable

logger = logging.getLogger("app.ocr.tiered")

_NON_TEXT_RATIO_RE = re.compile(r"[^A-Za-z0-9\s]")


def text_quality(text: str, *, min_chars: int, min_alpha_ratio: float) -> bool:
    """Cheap deterministic OCR-quality check.

    Returns True when the transcription plausibly captures real document
    text: enough characters, and the majority of them alphanumeric (classical
    OCR failures — handwriting, heavy stamps — produce short or garbled
    output dominated by punctuation).
    """
    stripped = (text or "").strip()
    if len(stripped) < min_chars:
        return False
    non_text = sum(
        1 for ch in stripped if _NON_TEXT_RATIO_RE.match(ch) is not None
    )
    alpha_ratio = 1.0 - (non_text / max(len(stripped), 1))
    return alpha_ratio >= min_alpha_ratio


class TesseractOcr:
    """Thin wrapper over the local tesseract binary."""

    def __init__(self, tesseract_cmd: str | None = None) -> None:
        import pytesseract  # imported lazily so a missing package degrades gracefully

        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        self._pytesseract = pytesseract

    def ocr(self, image_path: Path) -> str:
        return self._pytesseract.image_to_string(str(image_path)) or ""


def build_ocr_processor(
    vision_provider: Any,  # BaseVisionProvider | None
    settings: Any,
) -> Callable[[Path], str] | None:
    """Build the tiered OCR processor.

    Returns:
      - a tiered callable when tesseract is available (OCR first, VLM
        escalation on poor output),
      - the provider's VLM-only processor when tesseract is unavailable
        (graceful degradation to the previous behavior),
      - None when even the VLM provider is disabled.

    Never raises.
    """
    if settings is None:
        return vision_provider.ocr_processor if vision_provider else None
    provider_name = (settings.ocr_provider or "").strip().lower()

    tesseract: TesseractOcr | None = None
    if provider_name in {"tesseract", "auto"}:
        try:
            import pytesseract  # noqa: F401 — availability probe
        except ImportError:
            logger.warning(
                "OCR_PROVIDER=tesseract but pytesseract is not installed; "
                "OCR tier disabled — falling back to the VLM processor. "
                "Install with: pip install pytesseract (and the tesseract binary)."
            )
        else:
            cmd = settings.tesseract_cmd or shutil.which("tesseract")
            try:
                tesseract = TesseractOcr(cmd)
                # Probe the binary once so a missing install degrades now,
                # not on the first scanned page.
                tesseract.ocr if tesseract else None
            except Exception as exc:  # noqa: BLE001 — degrade to VLM-only
                logger.warning(
                    "Tesseract unavailable (%s); OCR tier disabled — "
                    "falling back to the VLM processor. Install the tesseract "
                    "binary and/or set TESSERACT_CMD.", exc,
                )
                tesseract = None

    if tesseract is None:
        return vision_provider.ocr_processor if vision_provider else None

    min_chars = int(getattr(settings, "ocr_min_chars", 40))
    min_alpha_ratio = float(getattr(settings, "ocr_min_alpha_ratio", 0.55))
    escalate = bool(getattr(settings, "ocr_escalate_to_vlm", True))

    def tiered_ocr_processor(image_path: Path) -> str:
        image_path = Path(image_path)
        try:
            ocr_text = tesseract.ocr(image_path)
        except Exception as exc:  # noqa: BLE001 — escalate below
            logger.warning("Tesseract OCR failed (%s); escalating to VLM", exc)
            ocr_text = ""

        if text_quality(ocr_text, min_chars=min_chars, min_alpha_ratio=min_alpha_ratio):
            return ocr_text

        if not escalate or vision_provider is None:
            return ocr_text  # poor, but real OCR text beats nothing

        try:
            vlm_text = vision_provider.ocr_processor(image_path)
            if vlm_text and (
                text_quality(
                    vlm_text, min_chars=min_chars, min_alpha_ratio=min_alpha_ratio
                )
                or len(vlm_text.strip()) > len(ocr_text.strip())
            ):
                return vlm_text
            return ocr_text or vlm_text
        except Exception as exc:  # noqa: BLE001 — both tiers failed
            logger.warning("VLM OCR escalation failed (%s); using tesseract output", exc)
            return ocr_text

    return tiered_ocr_processor
