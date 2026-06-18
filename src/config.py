from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    output_dir: str | Path = "output"
    demucs_model: str = "htdemucs_ft"
    demucs_shifts: int = 1
    demucs_overlap: float = 0.25
    quantize_division: int = 4
    ghost_note_threshold: float = 0.1
    ssondo_head: str = "openmic"
    key_fmin: int = 400
    key_fmax: int = 500
    a4_min: int = 420
    a4_max: int = 460
    identification_skip_stems: tuple[str, ...] = ("drums", "vocals")
    drum_stems: tuple[str, ...] = ("drums",)
    device: str = ""
