# MIDI.ai

MIDI.ai is a modular audio processing framework that converts raw polyphonic audio into structured MIDI data, using deep learning models for source separation, transcription, and instrument classification.

## Project Overview

The system breaks Automatic Music Transcription (AMT) into specialized sub-tasks:

1. Isolate individual instruments via source separation
2. Analyze global musical features (tempo, key, tuning)
3. Classify instrument timbres and assign General MIDI programs
4. Transcribe each stem to MIDI with quantization and artifact removal
5. Merge all stems into a single synchronized multi-track MIDI file

## Pipeline Stages

### 1. Source Separation (Demucs)

Input audio is separated into **Drums, Bass, Vocals, Other** using Hybrid Transformer Demucs (v4) with the `htdemucs_ft` fine-tuned model. The model is loaded once per pipeline instance (not per file), and separated stems are cached via SHA256 content hash so re-processing skips re-separation.

### 2. Music Information Retrieval (Librosa)

- **BPM**: Detected from the Drums stem for clearest transient information
- **Key**: Krumhansl-Schmuckler profile correlation on chroma features
- **Tuning**: A4 reference estimation (defaults to 440Hz)

### 3. Instrument Classification

- **Bass stem** → Electric Bass (pick) — GM 34
- **Vocals stem** → Choir Aahs — GM 52
- **Other stem** → Classified by S-SONDO (OpenMIC head, 20 instrument classes)
- **Drums** → Routed to MIDI percussion channel (channel 10)

S-SONDO replaces the previous YAMNet classifier, providing 20 purpose-built instrument classes (accordion, banjo, bass, cello, clarinet, cymbals, drums, flute, guitar, mallet_percussion, mandolin, organ, piano, saxophone, synthesizer, trombone, trumpet, ukulele, violin, voice) with a lightweight PyTorch model.

### 4. Transcription

Two transcription engines run in parallel on their respective stems:

- **Pitched stems** (bass, vocals, other) — Basic Pitch (batched `predict_and_save`)
- **Drums** — ADTOF (dedicated drum transcription with proper GM percussion mapping)

Basic Pitch and ADTOF are lazy-imported at call time to avoid forcing model graph construction at module load.

### 5. Post-Processing

- **Quantization**: Notes snapped to a 1/16th note grid; minimum-duration filter removes sub-16th artifacts
- **Ghost-note filter**: Applied post-quantization to avoid creating zero-duration artifacts
- **Note overlap resolution**: Per-pitch start-time shifting prevents overlapping notes
- **Velocity refinement**: RMS-based dynamics (per-stem audio envelope → MIDI velocity 1–127)
- **Program Assignment**: GM programs assigned per stem based on classification

### 6. Merge

All per-stem MIDI files are merged into a single multi-track `.mid` file with correct BPM, program numbers, drum channel assignment, trailing silence trim, and named tracks.

## Output

```
output/<input_name>/
├── stems/
│   └── htdemucs/<input_name>/
│       ├── drums.wav
│       ├── bass.wav
│       ├── other.wav
│       └── vocals.wav
├── midi/
│   ├── drums.mid
│   ├── bass.mid
│   ├── other.mid
│   └── vocals.mid
└── <input_name>.mid          # merged multi-track output
```

## Architecture

- `audio_pipeline.py` — CLI entry point (defaults to `input/` directory, single-MP3 guard)
- `src/pipeline.py` — Orchestrator; error-handled per-stage execution
- `src/separation.py` — Demucs inference (htdemucs_ft) + stem caching
- `src/analysis.py` — BPM, key, tuning estimation
- `src/identification.py` — S-SONDO instrument classifier + GM mapping
- `src/transcription.py` — Basic Pitch (pitched) + ADTOF (drums) transcription
- `src/postprocessing.py` — Quantization, overlap resolution, velocity refinement, merge
- `src/config.py` — Centralized `Config` dataclass
- `src/exceptions.py` — Custom exception hierarchy + `StageResult`
- `src/logging_config.py` — Logging setup (stderr); JSON output on stdout
- `src/utils.py` — NumpyEncoder for JSON serialization, torchaudio monkeypatch
- `tests/` — pytest suite (post-processing, merge, utilities)

## Installation

```bash
git clone https://github.com/SankalpKrish/MIDI.ai.git
cd MIDI.ai
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e .
```

Python 3.10–3.11 recommended for TensorFlow compatibility. A GPU with CUDA support is recommended for PyTorch components.

## Usage

```bash
# Default — reads from input/ directory
python audio_pipeline.py

# Explicit file or directory
python audio_pipeline.py <input> [--output_dir OUTPUT] [--verbose] [--no-cache]
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `input` | Path to audio file, directory, or glob pattern (default: `input/`) |
| `--output_dir` | Output directory (default: `output/`) |
| `--verbose`, `-v` | Enable debug logging |
| `--no-cache` | Skip stem cache (re-run Demucs) |

**Notes:**
- Default mode reads from `input/`. Place a single audio file there before running.
- Directories with more than one MP3 file will error — specify a single file directly.
- Audio library files live in `library/` and must be copied to `input/` before processing.

**Examples:**

```bash
# Single file
python audio_pipeline.py song.wav

# Directory (processes all .wav/.mp3/.flac)
python audio_pipeline.py input/ --verbose

# Glob pattern
python audio_pipeline.py "tracks/*.mp3"

# Batch results written to output/_batch_results.json
```

**As an installed CLI:**

```bash
midi-ai song.wav --verbose
```

## Docker

```bash
docker build -t midi-ai .
docker run --gpus all -v $(pwd)/input:/input -v $(pwd)/output:/output midi-ai /input/song.wav --output_dir /output
```

## CI

GitHub Actions runs ruff linting, pytest, and mypy on push/PR (ubuntu + windows).

## Future Improvements

- VST plugin for DAW integration
- Swing/triplet quantization
- MusicXML export
- Chord detection / harmonic annotation
- Web API (FastAPI)
- Real-time / streaming transcription
