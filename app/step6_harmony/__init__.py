"""Step 6 Harmony Analysis package for NoteLens."""
from app.step6_harmony.pipeline import (
    analyze_musicxml_harmony,
    apply_key_edit,
    apply_patches_to_analysis,
    list_builtin_examples,
    regranulate_analysis,
    resolve_harmony_engine_status,
)

from app.step6_harmony.schema import (
    CANONICAL_FORMAT_PROMPT_SPEC,
    CANONICAL_QUALITIES,
    normalize_chord_symbol,
    normalize_harmony_event,
    normalize_quality,
    normalize_roman,
)

__all__ = [
    "CANONICAL_FORMAT_PROMPT_SPEC",
    "CANONICAL_QUALITIES",
    "analyze_musicxml_harmony",
    "apply_key_edit",
    "apply_patches_to_analysis",
    "list_builtin_examples",
    "normalize_chord_symbol",
    "normalize_harmony_event",
    "normalize_quality",
    "normalize_roman",
    "regranulate_analysis",
    "resolve_harmony_engine_status",
]
