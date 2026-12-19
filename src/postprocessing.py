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

    @staticmethod
    def merge_sustained_notes(notes: list[pretty_midi.Note], max_gap_s: float = 0.08) -> list[pretty_midi.Note]:
        by_pitch: dict[int, list[pretty_midi.Note]] = {}
        for n in notes:
            by_pitch.setdefault(n.pitch, []).append(n)

        merged: list[pretty_midi.Note] = []
        for pitch, pitch_notes in by_pitch.items():
            pitch_notes.sort(key=lambda n: n.start)
            current = pitch_notes[0]
            for nxt in pitch_notes[1:]:
                if nxt.start - current.end < max_gap_s:
                    current.end = max(current.end, nxt.end)
                    current.velocity = max(current.velocity, nxt.velocity)
                else:
                    merged.append(current)
                    current = nxt
            merged.append(current)
        merged.sort(key=lambda n: n.start)
        return merged

    def clean_and_quantize(self, midi_path: str | Path, bpm: float, program_number: int | None = None, is_drum: bool | None = None, quant_mode: str = "groove", swing_percent: float = 50.0, quant_strength: float = 0.6, sustain_merge_stems: set[str] | None = None) -> None:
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
                    if quant_mode == "hard":
                        snapped_start = round(note.start / sixteenth_duration) * sixteenth_duration
                        snapped_end = round(note.end / sixteenth_duration) * sixteenth_duration
                    elif quant_mode == "swing":
                        even_division = 2
                        step = sixteenth_duration
                        snapped_start = round(note.start / step) * step
                        snapped_end = round(note.end / step) * step
                        index = int(round(note.start / step))
                        if index % 2 == 1:
                            delay = (swing_percent - 50.0) / 50.0 * step * 0.5
                            snapped_start += delay
                            index_end = int(round(note.end / step))
                            if index_end % 2 == 1:
                                snapped_end += delay
                    else:
                        snapped_start = round(note.start / sixteenth_duration) * sixteenth_duration
                        snapped_end = round(note.end / sixteenth_duration) * sixteenth_duration
                        note.start = note.start + (snapped_start - note.start) * quant_strength
                        note.end = note.end + (snapped_end - note.end) * quant_strength
                        snapped_start = note.start
                        snapped_end = note.end

                    note.start = snapped_start
                    note.end = snapped_end
                    if note.end <= note.start or (note.end - note.start) < min_duration:
                        continue
                    cleaned_notes.append(note)

                if sustain_merge_stems and instrument.name in sustain_merge_stems:
                    cleaned_notes = self.merge_sustained_notes(cleaned_notes)
                cleaned_notes = self._resolve_overlaps(cleaned_notes, min_duration)
                new_inst.notes = cleaned_notes
                new_inst.pitch_bends = instrument.pitch_bends
                new_inst.control_changes = instrument.control_changes
                new_pm.instruments.append(new_inst)

            new_pm.write(str(midi_path))
            logger.info("Cleaned and quantized %s (BPM: %s, Program: %s, mode: %s)", midi_path, bpm, target_program, quant_mode)

        except Exception as e:
            logger.error("Failed to clean MIDI %s: %s", midi_path, e)

    @staticmethod
    def _resolve_overlaps(notes: list[pretty_midi.Note], min_duration: float) -> list[pretty_midi.Note]:
        DUPLICATE_EPSILON = 0.030
        by_pitch: dict[int, list[pretty_midi.Note]] = {}
        for n in notes:
            by_pitch.setdefault(n.pitch, []).append(n)

        result: list[pretty_midi.Note] = []
        for pitch, pitch_notes in by_pitch.items():
            pitch_notes.sort(key=lambda n: n.start)
            i = 0
            while i < len(pitch_notes):
                current = pitch_notes[i]
                best = current
                j = i + 1
                while j < len(pitch_notes):
                    nxt = pitch_notes[j]
                    gap = nxt.start - current.start
                    overlap = min(best.end, nxt.end) - max(best.start, nxt.start)
                    if gap < DUPLICATE_EPSILON and overlap > 0:
                        if nxt.end > best.end:
                            best.end = nxt.end
                            best.velocity = max(best.velocity, nxt.velocity)
                    else:
                        if nxt.start >= best.end:
                            break
                        nxt.start = best.end
                        nxt.end = max(nxt.end, best.end + min_duration)
                    j += 1
                if best.end - best.start >= min_duration:
                    result.append(best)
                i = j
        return result

    def refine_velocities(self, midi_path: str | Path, audio_path: str | Path) -> None:
        W_RMS = 0.6
        W_SHARP = 0.4
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            sharpness = np.diff(onset_env, prepend=0)
            sharpness = np.maximum(sharpness, 0.0)
            sharp_max = sharpness.max()
            sharp_normed = sharpness / sharp_max if sharp_max > 0 else sharpness

            pm = pretty_midi.PrettyMIDI(str(midi_path))
            db_floor, db_ceil = -50.0, -5.0
            rms_values = []
            for inst in pm.instruments:
                for note in inst.notes:
                    start_s = max(0, int((note.start - 0.005) * sr))
                    end_s = min(len(y), int((note.start + 0.050) * sr))
                    if end_s <= start_s + int(0.005 * sr):
                        continue
                    seg = y[start_s:end_s]
                    window_size = int(0.010 * sr)
                    step = int(0.002 * sr)
                    best_rms = 0.0
                    for w_start in range(0, len(seg) - window_size + 1, step):
                        sub = seg[w_start:w_start + window_size]
                        rms_sub = float(np.sqrt(np.mean(sub * sub) + 1e-12))
                        if rms_sub > best_rms:
                            best_rms = rms_sub
                    rms_values.append((note, best_rms))

            if not rms_values:
                return

            rms_vals = np.array([r for _, r in rms_values])
            rms_min, rms_max = rms_vals.min(), rms_vals.max()
            rms_range = rms_max - rms_min if rms_max > rms_min else 1.0

            for note, best_rms in rms_values:
                db = 20.0 * np.log10(best_rms + 1e-12)
                rms_norm = (db - db_floor) / (db_ceil - db_floor)
                rms_norm = max(0.0, min(1.0, rms_norm))
                rms_norm_local = (best_rms - rms_min) / rms_range

                frame = int(librosa.time_to_frames(note.start, sr=sr))
                sharp_val = sharp_normed[min(frame, len(sharp_normed) - 1)] if len(sharp_normed) > 0 else 0.0

                velocity_norm = W_RMS * rms_norm + W_SHARP * sharp_val
                velocity_norm = max(0.0, min(1.0, velocity_norm))
                note.velocity = max(1, min(127, int(round(1 + velocity_norm * 126))))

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
