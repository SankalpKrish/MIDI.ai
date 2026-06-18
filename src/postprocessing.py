from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pretty_midi
import librosa

logger = logging.getLogger(__name__)

class MidiPostProcessor:
    def assign_program_number(self, midi_path: str | Path, program_number: int) -> bool:
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            for instrument in pm.instruments:
                if not instrument.is_drum:
                    instrument.program = program_number
            pm.write(str(midi_path))
            logger.info("Assigned program %d to %s", program_number, midi_path)
            return True
        except Exception as e:
            logger.error("Failed to assign program to %s: %s", midi_path, e)
            return False

    def clean_and_quantize(self, midi_path: str | Path, bpm: float, program_number: int | None = None, is_drum: bool | None = None) -> None:
        try:
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            new_pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
            sixteenth_duration = 60.0 / bpm / 4.0

            for instrument in pm.instruments:
                drum_flag = is_drum if is_drum is not None else instrument.is_drum
                target_program = program_number if (program_number is not None and not drum_flag) else instrument.program

                new_inst = pretty_midi.Instrument(
                    program=target_program,
                    is_drum=drum_flag,
                    name=instrument.name
                )

                min_duration = sixteenth_duration / 2.0
                cleaned_notes: list[pretty_midi.Note] = []
                for note in instrument.notes:
                    note.start = round(note.start / sixteenth_duration) * sixteenth_duration
                    note.end = round(note.end / sixteenth_duration) * sixteenth_duration
                    if note.end <= note.start or (note.end - note.start) < min_duration:
                        continue
                    cleaned_notes.append(note)

                cleaned_notes = self._resolve_overlaps(cleaned_notes, min_duration)
                new_inst.notes = cleaned_notes
                new_inst.pitch_bends = instrument.pitch_bends
                new_inst.control_changes = instrument.control_changes
                new_pm.instruments.append(new_inst)

            new_pm.write(str(midi_path))
            logger.info("Cleaned and quantized %s (BPM: %s, Program: %s)", midi_path, bpm, target_program)

        except Exception as e:
            logger.error("Failed to clean MIDI %s: %s", midi_path, e)

    @staticmethod
    def _resolve_overlaps(notes: list[pretty_midi.Note], min_duration: float) -> list[pretty_midi.Note]:
        by_pitch: dict[int, list[pretty_midi.Note]] = {}
        for n in notes:
            by_pitch.setdefault(n.pitch, []).append(n)

        result: list[pretty_midi.Note] = []
        for pitch, pitch_notes in by_pitch.items():
            pitch_notes.sort(key=lambda n: n.start)
            prev_end = 0.0
            for n in pitch_notes:
                if n.start < prev_end:
                    n.start = prev_end
                    n.end = max(n.end, prev_end + min_duration)
                if n.end - n.start >= min_duration:
                    result.append(n)
                prev_end = max(prev_end, n.end)
        return result

    def refine_velocities(self, midi_path: str | Path, audio_path: str | Path) -> None:
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            pm = pretty_midi.PrettyMIDI(str(midi_path))
            db_floor, db_ceil = -50.0, -5.0
            for inst in pm.instruments:
                for note in inst.notes:
                    start_s = max(0, int((note.start - 0.005) * sr))
                    end_s = min(len(y), int((note.start + 0.020) * sr))
                    if end_s <= start_s:
                        continue
                    seg = y[start_s:end_s]
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    db = 20.0 * np.log10(rms + 1e-12)
                    x = (db - db_floor) / (db_ceil - db_floor)
                    x = max(0.0, min(1.0, x))
                    note.velocity = max(1, min(127, int(round(1 + x * 126))))
            pm.write(str(midi_path))
            logger.info("Refined velocities for %s", midi_path)
        except Exception as e:
            logger.warning("Velocity refinement failed for %s: %s", midi_path, e)

    def merge(self, midi_paths: dict[str, str | Path], bpm: float, out_path: str | Path, is_drum_stems: set[str] | None = None) -> str:
        if is_drum_stems is None:
            is_drum_stems = set()
        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        last_note_end = 0.0
        for stem_name, stem_path in midi_paths.items():
            try:
                stem_pm = pretty_midi.PrettyMIDI(str(stem_path))
                for inst in stem_pm.instruments:
                    merged_inst = pretty_midi.Instrument(
                        program=inst.program,
                        is_drum=(stem_name in is_drum_stems) or inst.is_drum,
                        name=stem_name,
                    )
                    merged_inst.notes = inst.notes
                    merged_inst.pitch_bends = inst.pitch_bends
                    merged_inst.control_changes = inst.control_changes
                    pm.instruments.append(merged_inst)
                    for note in inst.notes:
                        if note.end > last_note_end:
                            last_note_end = note.end
            except Exception as e:
                logger.warning("Skipping %s during merge: %s", stem_name, e)
        pm.write(str(out_path))
        logger.info("Merged %d stems into %s (%.2fs)", len(midi_paths), out_path, last_note_end)
        return str(out_path)
