from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe audio locally and assign generic speaker labels."
    )
    parser.add_argument("--input-audio", required=True, help="Path to an audio file.")
    parser.add_argument("--output-dir", required=True, help="Directory for output files.")
    parser.add_argument(
        "--pydeps",
        required=True,
        help="Directory with faster-whisper, speechbrain, torchaudio, and sklearn.",
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="Directory for downloaded local model weights.",
    )
    parser.add_argument("--language", default="ru", help="Language hint for whisper.")
    parser.add_argument(
        "--model",
        default="large-v3",
        help="faster-whisper model size or path, for example 'small' or 'medium'.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=4,
        help="Expected number of active speakers.",
    )
    parser.add_argument(
        "--input-media",
        default="",
        help="Optional source media file. When provided, audio is extracted from it without lossy re-encoding.",
    )
    parser.add_argument(
        "--ffmpeg-python-path",
        default="",
        help="Optional directory containing imageio_ffmpeg for media extraction.",
    )
    parser.add_argument(
        "--vad-mode",
        choices=("off", "conservative", "default"),
        default="off",
        help="VAD strength for whisper. 'off' disables VAD, 'conservative' uses a milder filter.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device hint for whisper model, for example 'cuda' or 'cpu'.",
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        help="Compute type for whisper model, for example 'float16', 'int8_float16', or 'int8'.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Override CPU thread count. 0 means use all available threads.",
    )
    parser.add_argument(
        "--initial-prompt",
        default="",
        help="Optional prompt with domain terms to stabilize recognition.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=8,
        help="Beam size for whisper decoding.",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=8,
        help="Best-of count for non-zero temperature decoding.",
    )
    return parser.parse_args()


def format_timestamp(value: float) -> str:
    total_ms = int(round(value * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def l2_normalize(array):
    import numpy as np

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def merge_segments(segments: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for segment in segments:
        text = " ".join(segment["text"].split())
        if not text:
            continue
        if not merged:
            merged.append({**segment, "text": text})
            continue
        prev = merged[-1]
        gap = segment["start"] - prev["end"]
        if prev["speaker"] == segment["speaker"] and gap <= 0.8:
            prev["end"] = segment["end"]
            prev["duration"] = prev["end"] - prev["start"]
            prev["text"] = f"{prev['text']} {text}".strip()
        else:
            merged.append({**segment, "text": text})
    return merged


def parse_version_parts(value: str) -> tuple[int, ...]:
    text = value.lstrip("vV")
    parts: list[int] = []
    for token in text.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def find_windows_cuda_runtime_dirs() -> list[Path]:
    if os.name != "nt":
        return []

    runtime_dirs: list[Path] = []

    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.exists():
        cuda_versions = sorted(cuda_root.glob("v*"), key=lambda path: parse_version_parts(path.name), reverse=True)
        for version_dir in cuda_versions:
            version_parts = parse_version_parts(version_dir.name)
            if not version_parts or version_parts[0] != 12:
                continue
            bin_dir = version_dir / "bin"
            if (bin_dir / "cublas64_12.dll").exists():
                runtime_dirs.append(bin_dir)
                break

    cudnn_root = Path(r"C:\Program Files\NVIDIA\CUDNN")
    if cudnn_root.exists():
        cudnn_versions = sorted(cudnn_root.glob("v*"), key=lambda path: parse_version_parts(path.name), reverse=True)
        for version_dir in cudnn_versions:
            cuda_bins = sorted(
                (path for path in (version_dir / "bin").glob("*") if path.is_dir()),
                key=lambda path: parse_version_parts(path.name),
                reverse=True,
            )
            for cuda_bin in cuda_bins:
                cuda_parts = parse_version_parts(cuda_bin.name)
                if not cuda_parts or cuda_parts[0] != 12:
                    continue
                x64_dir = cuda_bin / "x64"
                if (x64_dir / "cudnn64_9.dll").exists():
                    runtime_dirs.append(x64_dir)
                    return runtime_dirs

    return runtime_dirs


def prepare_windows_cuda_runtime(device_hint: str) -> list[Path]:
    if os.name != "nt" or device_hint != "cuda":
        return []

    discovered_dirs = find_windows_cuda_runtime_dirs()
    if not discovered_dirs:
        return []

    current_path = os.environ.get("PATH", "")
    current_entries = {
        entry.lower()
        for entry in current_path.split(os.pathsep)
        if entry
    }
    added_dirs: list[Path] = []
    for path in discovered_dirs:
        normalized = str(path)
        if normalized.lower() in current_entries:
            continue
        added_dirs.append(path)
        current_entries.add(normalized.lower())

    if added_dirs:
        prefix = os.pathsep.join(str(path) for path in added_dirs)
        os.environ["PATH"] = prefix + os.pathsep + current_path if current_path else prefix
        cuda_bin = next((path for path in discovered_dirs if path.name.lower() == "bin"), None)
        if cuda_bin:
            os.environ.setdefault("CUDA_PATH", str(cuda_bin.parent))
            os.environ.setdefault("CUDA_PATH_V12_8", str(cuda_bin.parent))

    return added_dirs


def prepare_lossless_audio(input_audio: Path, input_media: Path | None, pydeps_path: Path | None, output_dir: Path) -> Path:
    if not input_media:
        return input_audio

    if not pydeps_path:
        raise RuntimeError("--ffmpeg-python-path is required when --input-media is used.")

    sys.path.insert(0, str(pydeps_path))
    import imageio_ffmpeg  # type: ignore

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    extracted_path = output_dir / f"{input_media.stem}.flac"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_media),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "flac",
        str(extracted_path),
    ]
    subprocess.run(cmd, check=True)
    return extracted_path


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(Path(args.pydeps).expanduser().resolve()))
    added_cuda_dirs = prepare_windows_cuda_runtime(args.device)
    if added_cuda_dirs:
        joined_dirs = ", ".join(str(path) for path in added_cuda_dirs)
        print(f"[setup] Added CUDA runtime directories to PATH: {joined_dirs}", flush=True)

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from faster_whisper import WhisperModel
    from sklearn.cluster import KMeans
    from speechbrain.inference.speaker import EncoderClassifier

    input_audio = Path(args.input_audio).expanduser().resolve()
    input_media = Path(args.input_media).expanduser().resolve() if args.input_media else None
    output_dir = Path(args.output_dir).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    ffmpeg_python_path = (
        Path(args.ffmpeg_python_path).expanduser().resolve() if args.ffmpeg_python_path else None
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if input_media:
        print(f"[0/5] Extracting lossless FLAC from {input_media}", flush=True)
        input_audio = prepare_lossless_audio(input_audio, input_media, ffmpeg_python_path, output_dir)
        print(f"[0/5] Using extracted audio {input_audio}", flush=True)

    print(f"[1/5] Loading audio from {input_audio}", flush=True)
    audio_data, sample_rate = sf.read(str(input_audio), always_2d=True)
    waveform = torch.from_numpy(audio_data.T).float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
        sample_rate = 16000

    print(f"[2/5] Loading whisper model from {args.model}", flush=True)
    cpu_threads = args.threads if args.threads > 0 else max(1, os.cpu_count() or 1)
    vad_filter = args.vad_mode != "off"
    vad_parameters = None
    if args.vad_mode == "conservative":
        vad_parameters = {
            "min_silence_duration_ms": 1000,
            "speech_pad_ms": 400,
        }
    actual_device = args.device
    actual_compute_type = args.compute_type
    try:
        whisper = WhisperModel(
            args.model,
            device=actual_device,
            compute_type=actual_compute_type,
            cpu_threads=cpu_threads,
            download_root=str(cache_dir / "faster_whisper"),
        )
    except Exception as exc:
        if args.device == "cuda":
            print(f"[2/5] CUDA init failed ({exc}), falling back to CPU int8", flush=True)
            actual_device = "cpu"
            actual_compute_type = "int8"
            whisper = WhisperModel(
                args.model,
                device=actual_device,
                compute_type=actual_compute_type,
                cpu_threads=cpu_threads,
                download_root=str(cache_dir / "faster_whisper"),
            )
        else:
            raise
    print("[2/5] Running whisper transcription", flush=True)
    transcribe_kwargs = {
        "audio": str(input_audio),
        "language": args.language,
        "beam_size": args.beam_size,
        "best_of": args.best_of,
        "vad_filter": vad_filter,
        "vad_parameters": vad_parameters,
        "word_timestamps": False,
        "condition_on_previous_text": True,
        "initial_prompt": args.initial_prompt or None,
    }
    segments_iter, info = whisper.transcribe(**transcribe_kwargs)
    try:
        whisper_segments = list(segments_iter)
    except Exception as exc:
        message = str(exc).lower()
        if actual_device == "cuda" and ("cublas" in message or "cuda" in message):
            print(f"[2/5] CUDA runtime failed during transcription ({exc}), retrying on CPU int8", flush=True)
            actual_device = "cpu"
            actual_compute_type = "int8"
            whisper = WhisperModel(
                args.model,
                device=actual_device,
                compute_type=actual_compute_type,
                cpu_threads=cpu_threads,
                download_root=str(cache_dir / "faster_whisper"),
            )
            segments_iter, info = whisper.transcribe(**transcribe_kwargs)
            whisper_segments = list(segments_iter)
        else:
            raise
    if not whisper_segments:
        raise RuntimeError("No speech segments were transcribed.")
    print(f"[2/5] Whisper produced {len(whisper_segments)} raw segments", flush=True)

    speaker_device = "cpu"
    cuda_module = getattr(torch, "cuda", None)
    if actual_device == "cuda" and cuda_module and hasattr(cuda_module, "is_available"):
        try:
            if torch.cuda.is_available():
                speaker_device = "cuda"
        except Exception:
            speaker_device = "cpu"

    print(f"[3/5] Loading speaker encoder on {speaker_device}", flush=True)
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(cache_dir / "speechbrain_spkrec"),
        run_opts={"device": speaker_device},
    )

    print("[4/5] Computing speaker embeddings", flush=True)
    segment_rows: list[dict] = []
    embeddings: list[np.ndarray] = []
    for index, segment in enumerate(whisper_segments):
        start = max(0.0, float(segment.start))
        end = max(start, float(segment.end))
        start_sample = int(start * sample_rate)
        end_sample = int(end * sample_rate)
        clip = waveform[:, start_sample:end_sample]
        if clip.numel() == 0:
            continue
        min_samples = int(sample_rate * 1.0)
        if clip.shape[1] < min_samples:
            clip = torch.nn.functional.pad(clip, (0, min_samples - clip.shape[1]))
        with torch.no_grad():
            embedding = classifier.encode_batch(clip).squeeze().cpu().numpy().astype("float32")
        segment_rows.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "duration": end - start,
                "text": segment.text.strip(),
            }
        )
        embeddings.append(embedding)
        if (index + 1) % 10 == 0 or (index + 1) == len(whisper_segments):
            print(f"[4/5] Embedded {index + 1}/{len(whisper_segments)} segments", flush=True)

    if not segment_rows:
        raise RuntimeError("No usable segments were produced for diarization.")

    print("[5/5] Clustering speakers and writing outputs", flush=True)
    x = np.vstack(embeddings)
    x = l2_normalize(x)
    n_clusters = min(max(1, args.num_speakers), len(segment_rows))
    clusterer = KMeans(n_clusters=n_clusters, random_state=0, n_init=20)
    labels = clusterer.fit_predict(x)

    for row, label in zip(segment_rows, labels):
        row["speaker"] = f"SPEAKER_{int(label) + 1}"

    merged_segments = merge_segments(segment_rows)

    speaker_samples: dict[str, list[dict]] = defaultdict(list)
    for row in merged_segments:
        speaker_samples[row["speaker"]].append(
            {
                "start": row["start"],
                "end": row["end"],
                "midpoint": round((row["start"] + row["end"]) / 2.0, 3),
                "duration": row["duration"],
                "text": row["text"],
            }
        )

    for speaker, rows in list(speaker_samples.items()):
        rows.sort(key=lambda item: item["duration"], reverse=True)
        speaker_samples[speaker] = rows[:5]

    raw_path = output_dir / "segments_with_generic_speakers.json"
    transcript_path = output_dir / "transcript_generic_speakers.txt"
    samples_path = output_dir / "speaker_samples.json"
    info_path = output_dir / "transcription_info.json"

    raw_path.write_text(json.dumps(merged_segments, ensure_ascii=False, indent=2), encoding="utf-8")
    samples_path.write_text(json.dumps(speaker_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    info_path.write_text(
        json.dumps(
            {
                "language": getattr(info, "language", args.language),
                "duration": getattr(info, "duration", None),
                "duration_after_vad": getattr(info, "duration_after_vad", None),
                "num_input_segments": len(whisper_segments),
                "num_output_segments": len(merged_segments),
                "num_speakers_requested": args.num_speakers,
                "num_speakers_clustered": n_clusters,
                "model": args.model,
                "device": actual_device,
                "compute_type": actual_compute_type,
                "threads": cpu_threads,
                "vad_mode": args.vad_mode,
                "input_audio": str(input_audio),
                "beam_size": args.beam_size,
                "best_of": args.best_of,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    transcript_lines = [
        f"[{format_timestamp(row['start'])} - {format_timestamp(row['end'])}] {row['speaker']}: {row['text']}"
        for row in merged_segments
        if row["text"]
    ]
    # Write the human-readable transcript with a BOM so Windows tools detect UTF-8 reliably.
    transcript_path.write_text("\n".join(transcript_lines) + "\n", encoding="utf-8-sig")

    print(
        json.dumps(
            {
                "raw_path": str(raw_path),
                "transcript_path": str(transcript_path),
                "samples_path": str(samples_path),
                "info_path": str(info_path),
                "segments": len(merged_segments),
                "speakers": sorted(speaker_samples.keys()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
