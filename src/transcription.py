from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import pretty_midi
import numpy as np

from src.postprocessing import MidiPostProcessor

logger = logging.getLogger(__name__)


class AudioTranscriber:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.post_processor = MidiPostProcessor()

    def transcribe(
        self,
        stems: dict[str, str | Path],
        bpm: float,
        identification_results: dict[str, Any] | None = None,
        drum_stems: set[str] | None = None,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        if drum_stems is None:
            drum_stems = set()

        midi_paths: dict[str, str] = {}
        program_assignments: dict[str, Any] = {}
        pitch_stems = {k: v for k, v in stems.items() if k not in drum_stems}
        drum_only = {k: v for k, v in stems.items() if k in drum_stems}

        self._transcribe_pitch_stems(pitch_stems, bpm, identification_results, midi_paths, program_assignments)

        self._transcribe_drum_stems(drum_only, bpm, identification_results, midi_paths, program_assignments)

        return midi_paths, program_assignments

    def _transcribe_pitch_stems(
        self,
        stems: dict[str, str | Path],
        bpm: float,
        identification_results: dict[str, Any] | None,
        midi_paths: dict[str, str],
        program_assignments: dict[str, Any],
    ) -> None:
        if not stems:
            return
        from basic_pitch.inference import predict_and_save, ICASSP_2022_MODEL_PATH

        stem_paths = list(stems.values())
        batch_ok = False
        try:
            predict_and_save(
                [str(p) for p in stem_paths],
                str(self.output_dir),
                save_midi=True,
                sonify_midi=False,
                save_model_outputs=False,
                save_notes=False,
                model_or_model_path=ICASSP_2022_MODEL_PATH,
            )
            batch_ok = True
        except Exception as e:
            logger.error("Batch transcription failed, falling back to per-stem: %s", e)

        for stem_name, stem_path in stems.items():
            expected = self.output_dir / f"{Path(str(stem_path)).stem}_basic_pitch.mid"
            final_path = self.output_dir / f"{stem_name}.mid"
            if batch_ok and expected.exists():
                expected.replace(final_path)
            else:
                stem_list = [str(stem_path)]
                try:
                    predict_and_save(
                        stem_list,
                        str(self.output_dir),
                        save_midi=True,
                        sonify_midi=False,
                        save_model_outputs=False,
                        save_notes=False,
                        model_or_model_path=ICASSP_2022_MODEL_PATH,
                    )
                    if expected.exists():
                        expected.replace(final_path)
                    else:
                        logger.warning("No Basic Pitch output for %s", stem_name)
                        continue
                except Exception as e:
                    logger.error("Per-stem transcription failed for %s: %s", stem_name, e)
                    continue

            program_number = None
            if identification_results and stem_name in identification_results:
                program_number = identification_results[stem_name].get("program")

            self.post_processor.clean_and_quantize(str(final_path), bpm, program_number)
            self.post_processor.refine_velocities(str(final_path), str(stem_path))
            midi_paths[stem_name] = str(final_path)

            if program_number is not None:
                r = identification_results[stem_name]
                program_assignments[stem_name] = {
                    "program": program_number,
                    "program_name": r.get("program_name"),
                    "confidence": r.get("confidence"),
                    "matched_label": r.get("matched_label"),
                }

    def _transcribe_drum_stems(
        self,
        stems: dict[str, str | Path],
        bpm: float,
        identification_results: dict[str, Any] | None,
        midi_paths: dict[str, str],
        program_assignments: dict[str, Any],
    ) -> None:
        if not stems:
            return
        from adtof_pytorch import transcribe_to_midi as adtof_to_midi

        for stem_name, stem_path in stems.items():
            final_path = self.output_dir / f"{stem_name}.mid"
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_mid = Path(tmpdir) / "drums_adtof.mid"
                    adtof_to_midi(str(stem_path), str(tmp_mid))
                    if not tmp_mid.exists():
                        logger.warning("ADTOF produced no output for %s", stem_name)
                        continue
                    kit = self._merge_adtof_tracks(str(tmp_mid))
                    if not kit.notes:
                        logger.warning("ADTOF returned empty transcription for %s", stem_name)
                        continue
                    kit = self._refine_drum_velocities(kit, str(stem_path))
                    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
                    pm.instruments.append(kit)
                    pm.write(str(final_path))
            except Exception as e:
                logger.error("Drum transcription failed for %s: %s", stem_name, e)
                continue

            self.post_processor.clean_and_quantize(str(final_path), bpm, is_drum=True)
            midi_paths[stem_name] = str(final_path)
            if identification_results and stem_name in identification_results:
                r = identification_results[stem_name]
                program_assignments[stem_name] = {
                    "program": r.get("program"),
                    "program_name": r.get("program_name"),
                    "confidence": r.get("confidence"),
                    "matched_label": r.get("matched_label"),
                }

    def _merge_adtof_tracks(self, mid_path: str) -> pretty_midi.Instrument:
        pm = pretty_midi.PrettyMIDI(mid_path)
        kit = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
        for inst in pm.instruments:
            kit.notes.extend(
                pretty_midi.Note(
                    start=float(n.start),
                    end=float(n.end),
                    pitch=int(n.pitch),
                    velocity=int(n.velocity) if n.velocity else 100,
                )
                for n in inst.notes
            )
        kit.notes.sort(key=lambda n: n.start)
        return kit

    def _refine_drum_velocities(
        self, kit: pretty_midi.Instrument, audio_path: str
    ) -> pretty_midi.Instrument:
        import librosa
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        db_floor, db_ceil = -50.0, -5.0
        for n in kit.notes:
            start_s = max(0, int((n.start - 0.005) * sr))
            end_s = min(len(y), int((n.start + 0.020) * sr))
            if end_s <= start_s:
                n.velocity = 100
                continue
            seg = y[start_s:end_s]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            db = 20.0 * np.log10(rms + 1e-12)
            x = (db - db_floor) / (db_ceil - db_floor)
            x = max(0.0, min(1.0, x))
            n.velocity = max(1, min(127, int(round(1 + x * 126))))
        return kit
