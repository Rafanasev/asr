from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib import request


API_URL = "https://api.openai.com/v1/audio/transcriptions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract audio from a meeting recording and request diarized transcription."
    )
    parser.add_argument("--input", required=True, help="Path to the source video file.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where audio, raw JSON, and transcript files will be stored.",
    )
    parser.add_argument(
        "--pydeps",
        required=True,
        help="Directory that contains the imageio-ffmpeg package.",
    )
    parser.add_argument(
        "--language",
        default="ru",
        help="Language hint passed to the transcription API.",
    )
    parser.add_argument(
        "--speaker-map",
        default="",
        help="JSON object that maps diarization labels to final speaker names.",
    )
    return parser.parse_args()


def format_timestamp(value: float) -> str:
    total_ms = int(round(value * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def build_multipart(fields: dict[str, str], file_field: str, file_path: Path) -> tuple[bytes, str]:
    boundary = f"----CodexBoundary{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    chunks: list[bytes] = []

    for key, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )

    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_path.read_bytes())
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    return body, boundary


def extract_audio(input_path: Path, output_path: Path, pydeps_path: Path) -> None:
    sys.path.insert(0, str(pydeps_path))
    import imageio_ffmpeg  # type: ignore

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "48k",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def transcribe(audio_path: Path, language: str) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    fields = {
        "model": "gpt-4o-transcribe-diarize",
        "response_format": "diarized_json",
        "chunking_strategy": "auto",
        "language": language,
    }
    body, boundary = build_multipart(fields, "file", audio_path)
    req = request.Request(
        API_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    with request.urlopen(req, timeout=3600) as response:
        payload = response.read()
    return json.loads(payload)


def render_transcript(data: dict[str, Any], speaker_map: dict[str, str]) -> str:
    segments = data.get("segments") or []
    lines: list[str] = []
    for segment in segments:
        raw_speaker = str(segment.get("speaker", "UNKNOWN"))
        speaker = speaker_map.get(raw_speaker, raw_speaker)
        start = format_timestamp(float(segment.get("start", 0.0)))
        end = format_timestamp(float(segment.get("end", 0.0)))
        text = " ".join(str(segment.get("text", "")).split())
        if not text:
            continue
        lines.append(f"[{start} - {end}] {speaker}: {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    pydeps_path = Path(args.pydeps).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = output_dir / f"{input_path.stem}.mp3"
    raw_path = output_dir / "diarized_raw.json"
    transcript_path = output_dir / "transcript_generic.txt"

    speaker_map: dict[str, str] = {}
    if args.speaker_map.strip():
        speaker_map = json.loads(args.speaker_map)

    extract_audio(input_path, audio_path, pydeps_path)
    if audio_path.stat().st_size > 25 * 1024 * 1024:
        raise RuntimeError(
            f"Audio file is too large for upload: {audio_path.stat().st_size} bytes."
        )

    result = transcribe(audio_path, args.language)
    raw_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    transcript_path.write_text(render_transcript(result, speaker_map), encoding="utf-8")

    summary = {
        "audio_path": str(audio_path),
        "audio_size_bytes": audio_path.stat().st_size,
        "raw_path": str(raw_path),
        "transcript_path": str(transcript_path),
        "segment_count": len(result.get("segments") or []),
        "speakers": sorted({str(seg.get("speaker", "UNKNOWN")) for seg in (result.get("segments") or [])}),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
