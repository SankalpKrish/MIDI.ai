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
    def __init__(self, output_dir: str | Path, quant_mode: str = "groove", swing_percent: float = 50.0, quant_strength: float = 0.6, pitch_engine: dict[str, str] | None = None, sustain_merge_stems: set[str] | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.post_processor = MidiPostProcessor()
        self.quant_mode = quant_mode
        self.swing_percent = swing_percent
        self.quant_strength = quant_strength
        self.pitch_engine = pitch_engine or {"bass": "crepe", "vocals": "crepe", "other": "poly"}
        self.sustain_merge_stems = sustain_merge_stems if sustain_merge_stems is not None else {"other", "vocals"}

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

        basic_pitch_stems = {}
        for stem_name, stem_path in stems.items():
            engine = self.pitch_engine.get(stem_name, "basic_pitch")
            final_path = None

            if engine == "crepe":
                try:
                    final_path = self._transcribe_crepe_mono(stem_path, bpm, stem_name)
                    if final_path is None:
                        logger.warning("Crepe failed for %s, falling back to Basic Pitch", stem_name)
                except Exception as e:
                    logger.warning("Crepe failed for %s: %s, falling back to Basic Pitch", stem_name, e)

            elif engine == "poly":
                try:
                    final_path = self._transcribe_poly_other(stem_path, bpm)
                    if final_path is None:
                        logger.warning("Poly model failed for %s, falling back to Basic Pitch", stem_name)
                except Exception as e:
                    logger.warning("Poly model failed for %s: %s, falling back to Basic Pitch", stem_name, e)

            if final_path is None:
                basic_pitch_stems[stem_name] = stem_path
                continue

            program_number = None
            if identification_results and stem_name in identification_results:
                program_number = identification_results[stem_name].get("program")

            self.post_processor.refine_velocities(str(final_path), str(stem_path))
            self.post_processor.clean_and_quantize(str(final_path), bpm, program_number, quant_mode=self.quant_mode, swing_percent=self.swing_percent, quant_strength=self.quant_strength, sustain_merge_stems=self.sustain_merge_stems)
            midi_paths[stem_name] = str(final_path)

            if program_number is not None:
                r = identification_results[stem_name]
                program_assignments[stem_name] = {
                    "program": program_number,
                    "program_name": r.get("program_name"),
                    "confidence": r.get("confidence"),
                    "matched_label": r.get("matched_label"),
                }

        if not basic_pitch_stems:
            return

        from basic_pitch.inference import predict_and_save, ICASSP_2022_MODEL_PATH

        stem_paths = list(basic_pitch_stems.values())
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

        for stem_name, stem_path in basic_pitch_stems.items():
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

            self.post_processor.refine_velocities(str(final_path), str(stem_path))
            self.post_processor.clean_and_quantize(str(final_path), bpm, program_number, quant_mode=self.quant_mode, swing_percent=self.swing_percent, quant_strength=self.quant_strength, sustain_merge_stems=self.sustain_merge_stems)
            midi_paths[stem_name] = str(final_path)

            if program_number is not None:
                r = identification_results[stem_name]
                program_assignments[stem_name] = {
                    "program": program_number,
                    "program_name": r.get("program_name"),
                    "confidence": r.get("confidence"),
                    "matched_label": r.get("matched_label"),
                }

    def _transcribe_crepe_mono(self, stem_path: str | Path, bpm: float, stem_name: str) -> str | None:
        CREPE_CONFIDENCE_THRESHOLD = 0.5
        SEMITONE_DEVIATION = 0.5
        try:
            import torch
            import torchcrepe
            import librosa
        except ImportError as e:
            logger.warning("torchcrepe not available: %s", e)
            return None

        try:
            y, sr_orig = librosa.load(stem_path, sr=None, mono=True)
            y_16k = librosa.resample(y, orig_sr=sr_orig, target_sr=16000) if sr_orig != 16000 else y

            pitch_periodicity = torchcrepe.predict(
                torch.from_numpy(y_16k).unsqueeze(0).unsqueeze(0),
                16000,
                "full",
                batch_size=64,
                return_periodicity=True,
                return_activation=False,
            )
            pitch_tensor, confidence_tensor = pitch_periodicity
            pitch_hz = pitch_tensor.squeeze().cpu().numpy().astype(np.float64)
            confidence = confidence_tensor.squeeze().cpu().numpy()

            if stem_name == "bass":
                fmin, fmax = 30.0, 400.0
                pitch_hz[(pitch_hz < fmin) | (pitch_hz > fmax)] = 0.0
                confidence[(pitch_hz == 0.0)] = 0.0

            pitch_midi = librosa.hz_to_midi(pitch_hz + 1e-12)
            pitch_midi = np.round(pitch_midi).astype(int)

            onsets = librosa.onset.onset_detect(y=y_16k, sr=16000, units="time")

            notes = []
            for onset_idx, onset_time in enumerate(onsets):
                next_onset = onsets[onset_idx + 1] if onset_idx + 1 < len(onsets) else len(y_16k) / 16000
                note_end = next_onset

                frame_start = max(0, int(onset_time * 16000 / 1024))
                frame_end = min(len(pitch_midi), int(next_onset * 16000 / 1024))
                frames_in_note = pitch_midi[frame_start:frame_end]
                conf_in_note = confidence[frame_start:frame_end]

                if len(frames_in_note) == 0:
                    continue

                valid_mask = conf_in_note >= CREPE_CONFIDENCE_THRESHOLD
                if not np.any(valid_mask):
                    continue

                valid_pitches = frames_in_note[valid_mask]
                median_pitch = int(np.median(valid_pitches))

                for i in range(len(valid_pitches) - 1):
                    if abs(valid_pitches[i] - valid_pitches[i + 1]) > SEMITONE_DEVIATION:
                        note_end = onset_time + (i + 1) * 1024 / 16000
                        break

                note = pretty_midi.Note(
                    velocity=100,
                    pitch=max(0, min(127, median_pitch)),
                    start=float(onset_time),
                    end=float(note_end),
                )
                if note.end > note.start:
                    notes.append(note)

            final_path = str(self.output_dir / f"{stem_name}.mid")
            pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
            inst = pretty_midi.Instrument(program=0, name=stem_name)
            inst.notes = notes
            pm.instruments.append(inst)
            pm.write(final_path)
            logger.info("Crepe transcription done for %s (%d notes)", stem_name, len(notes))
            return final_path

        except Exception as e:
            logger.error("Crepe transcription failed for %s: %s", stem_name, e)
            return None

    def _transcribe_poly_other(self, stem_path: str | Path, bpm: float) -> str | None:
        try:
            from piano_transcription_inference import PianoTranscription, sample_rate, load_audio
        except ImportError as e:
            logger.warning("piano_transcription_inference not available: %s", e)
            return None

        try:
            audio, _ = load_audio(str(stem_path), sr=sample_rate, mono=True)
            transcriptor = PianoTranscription(device='cpu', checkpoint_path=None)
            transcribed_dict = transcriptor.transcribe(audio, sr=sample_rate)

            final_path = str(self.output_dir / "other.mid")
            pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)

            est = transcribed_dict['est_source1']
            inst = pretty_midi.Instrument(program=0, name="other")

            for i in range(len(est['midi'])):
                note = pretty_midi.Note(
                    velocity=int(est['velocity'][i]),
                    pitch=int(est['midi'][i]),
                    start=float(est['start'][i] if hasattr(est['start'], '__getitem__') else est['start'].flat[i]),
                    end=float(est['end'][i] if hasattr(est['end'], '__getitem__') else est['end'].flat[i]),
                )
                if note.end > note.start:
                    inst.notes.append(note)

            if 'pedal' in transcribed_dict:
                pedal = transcribed_dict['pedal']
                for i in range(len(pedal.get('start', []))):
                    cc = pretty_midi.ControlChange(
                        number=64,
                        value=127,
                        time=float(pedal['start'][i]),
                    )
                    inst.control_changes.append(cc)
                    cc_off = pretty_midi.ControlChange(
                        number=64,
                        value=0,
                        time=float(pedal['end'][i]),
                    )
                    inst.control_changes.append(cc_off)

            pm.instruments.append(inst)
            pm.write(final_path)
            logger.info("Poly transcription done for other (%d notes, %d pedal events)", len(inst.notes), len(inst.control_changes))
            return final_path

        except Exception as e:
            logger.error("Poly transcription failed for other: %s", e)
            return None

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

            self.post_processor.clean_and_quantize(str(final_path), bpm, is_drum=True, quant_mode=self.quant_mode, swing_percent=self.swing_percent, quant_strength=self.quant_strength, sustain_merge_stems=self.sustain_merge_stems)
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
        W_RMS = 0.6
        W_SHARP = 0.4
        import librosa
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        sharpness = np.diff(onset_env, prepend=0)
        sharpness = np.maximum(sharpness, 0.0)
        sharp_max = sharpness.max()
        sharp_normed = sharpness / sharp_max if sharp_max > 0 else sharpness

        db_floor, db_ceil = -50.0, -5.0
        rms_values = []
        for n in kit.notes:
            start_s = max(0, int((n.start - 0.005) * sr))
            end_s = min(len(y), int((n.start + 0.050) * sr))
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
            rms_values.append((n, best_rms))

        if not rms_values:
            return kit

        rms_vals = np.array([r for _, r in rms_values])
        rms_min, rms_max = rms_vals.min(), rms_vals.max()
        rms_range = rms_max - rms_min if rms_max > rms_min else 1.0

        for n, best_rms in rms_values:
            db = 20.0 * np.log10(best_rms + 1e-12)
            rms_norm = (db - db_floor) / (db_ceil - db_floor)
            rms_norm = max(0.0, min(1.0, rms_norm))

            frame = int(librosa.time_to_frames(n.start, sr=sr))
            sharp_val = sharp_normed[min(frame, len(sharp_normed) - 1)] if len(sharp_normed) > 0 else 0.0

            velocity_norm = W_RMS * rms_norm + W_SHARP * sharp_val
            velocity_norm = max(0.0, min(1.0, velocity_norm))
            n.velocity = max(1, min(127, int(round(1 + velocity_norm * 126))))
        return kit
