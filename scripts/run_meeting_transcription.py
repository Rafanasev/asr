from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DIRECT_AUDIO_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff"}
MAX_CONTEXT_PROMPT_CHARS = 4000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reusable launcher for local meeting transcription. "
            "Accepts either a JSON config or explicit CLI arguments."
        )
    )
    parser.add_argument("--config", help="Optional path to a JSON config file.")
    parser.add_argument("--input", help="Path to an audio or video meeting file.")
    parser.add_argument("--num-speakers", type=int, help="Expected number of meeting participants.")
    parser.add_argument("--output-root", help="Directory where run folders will be created.")
    parser.add_argument("--run-name", help="Optional explicit name for the output folder.")
    parser.add_argument(
        "--keep-intermediate-audio",
        action="store_true",
        help="Keep the extracted temporary FLAC after a successful run.",
    )
    parser.add_argument("--pydeps", help="Path to the faster-whisper dependency bundle.")
    parser.add_argument("--ffmpeg-python-path", help="Path to the imageio_ffmpeg bundle.")
    parser.add_argument("--cache-dir", help="Directory for cached models and speaker encoders.")
    parser.add_argument("--model", help="Model name or local model path. Defaults to the local large-v3 cache.")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Preferred transcription device.")
    parser.add_argument("--compute-type", help="Compute type for whisper, for example float16 or int8.")
    parser.add_argument("--threads", type=int, help="Override CPU thread count. 0 means all available.")
    parser.add_argument(
        "--vad-mode",
        choices=("off", "conservative", "default"),
        help="Whisper VAD mode. Defaults to off.",
    )
    parser.add_argument("--beam-size", type=int, help="Beam size for whisper decoding.")
    parser.add_argument("--best-of", type=int, help="Best-of count for whisper decoding.")
    parser.add_argument("--initial-prompt", help="Optional initial prompt for recognition stabilization.")
    parser.add_argument(
        "--context-json",
        help="Optional path to a JSON file with names, terms, and other recognition hints.",
    )
    return parser.parse_args()


def load_config(path_value: str | None) -> dict[str, Any]:
    if not path_value:
        return {}
    config_path = Path(path_value).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file was not found: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object.")
    return data


def load_optional_json_object(path_value: str | None, label: str) -> tuple[Path | None, dict[str, Any]]:
    if not path_value:
        return None, {}
    resolved_path = Path(path_value).expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"{label} file was not found: {resolved_path}")
    raw_text = resolved_path.read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        return resolved_path, {}
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"{label} file must contain a JSON object.")
    return resolved_path, data


def pick_value(
    cli_value: Any,
    config: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    if cli_value not in (None, ""):
        return cli_value
    for key in keys:
        if key in config and config[key] not in (None, ""):
            return config[key]
    return default


def sanitize_name(value: str) -> str:
    text = re.sub(r"[^0-9A-Za-zА-Яа-я._-]+", "_", value.strip())
    text = text.strip("._-")
    return text[:80] or "transcription"


def make_unique_dir(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.parent / f"{path.name}_{index:02d}"
        if not candidate.exists():
            return candidate
        index += 1


def default_pydeps_path() -> Path:
    return Path.home() / "AppData" / "Local" / "Temp" / "zmt_local_asr"


def default_ffmpeg_pydeps_path() -> Path:
    return Path.home() / "AppData" / "Local" / "Temp" / "zmt_pydeps"


def default_cache_dir() -> Path:
    return WORKSPACE_ROOT / "var" / "transcription" / "cache"


def default_output_root() -> Path:
    return WORKSPACE_ROOT / "var" / "transcription" / "runs"


def default_model_reference() -> str:
    local_model = (
        Path.home()
        / "AppData"
        / "Local"
        / "Temp"
        / "zmt_model_cache_large_v3"
        / "faster-whisper-large-v3"
    )
    if local_model.exists():
        return str(local_model.resolve())
    return "large-v3"


def resolve_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def resolve_model(value: str) -> str:
    model_path = Path(value).expanduser()
    if model_path.exists():
        return str(model_path.resolve())
    return value


def as_clean_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        items: list[str] = []
        for item in value:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    items.append(text)
        return items
    return []


def format_person_hint(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""

    name = str(item.get("name") or item.get("display_name") or "").strip()
    if not name:
        return ""

    parts = [name]
    role = str(item.get("role") or "").strip()
    if role:
        parts.append(role)

    aliases = as_clean_list(item.get("aliases"))
    if aliases:
        parts.append(f"forms of address: {', '.join(aliases)}")

    notes = as_clean_list(item.get("notes"))
    if notes:
        parts.append("; ".join(notes))

    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} - {parts[1]}"
    return f"{parts[0]} - {parts[1]}; {'; '.join(parts[2:])}"


def format_term_hint(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""

    term = str(item.get("term") or item.get("name") or "").strip()
    if not term:
        return ""

    details: list[str] = []
    preferred_spelling = str(item.get("preferred_spelling") or "").strip()
    if preferred_spelling and preferred_spelling != term:
        details.append(f"preferred spelling: {preferred_spelling}")

    definition = str(item.get("definition") or item.get("meaning") or "").strip()
    if definition:
        details.append(definition)

    aliases = as_clean_list(item.get("aliases"))
    if aliases:
        details.append(f"variants: {', '.join(aliases)}")

    notes = as_clean_list(item.get("notes"))
    if notes:
        details.append("; ".join(notes))

    if not details:
        return term
    return f"{term} - {'; '.join(details)}"


def build_context_prompt(context: dict[str, Any]) -> str:
    if not context:
        return ""

    raw_names = context.get("names") or context.get("participants") or context.get("speakers") or []
    raw_terms = context.get("terms") or context.get("glossary") or context.get("vocabulary") or []
    raw_notes = context.get("notes") or context.get("hints") or []
    raw_orgs = context.get("organizations") or context.get("projects") or []

    names = [line for line in (format_person_hint(item) for item in raw_names) if line]
    terms = [line for line in (format_term_hint(item) for item in raw_terms) if line]
    notes = as_clean_list(raw_notes)
    organizations = as_clean_list(raw_orgs)

    sections = [
        "Recognition context. Meeting language: Russian.",
        "Use the names, terms, abbreviations, and spellings below only as recognition hints when they are actually heard in the recording.",
        "Prefer exact Russian spellings and exact abbreviations when the audio supports them.",
    ]
    if names:
        sections.append("Names and participants: " + " | ".join(names))
    if organizations:
        sections.append("Organizations and projects: " + " | ".join(organizations))
    if terms:
        sections.append("Terms and abbreviations: " + " | ".join(terms))
    if notes:
        sections.append("Additional hints: " + " | ".join(notes))

    prompt = "\n".join(section.strip() for section in sections if section.strip())
    if len(prompt) > MAX_CONTEXT_PROMPT_CHARS:
        prompt = prompt[: MAX_CONTEXT_PROMPT_CHARS - 3].rstrip() + "..."
    return prompt


def combine_prompts(*parts: str) -> str:
    normalized = [part.strip() for part in parts if part and part.strip()]
    return "\n\n".join(normalized)


def should_extract_audio(input_path: Path) -> bool:
    return input_path.suffix.lower() not in DIRECT_AUDIO_EXTENSIONS


def build_run_dir(output_root: Path, run_name: str | None, input_path: Path) -> Path:
    if run_name:
        base_name = sanitize_name(run_name)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{sanitize_name(input_path.stem)}_{timestamp}"
    return make_unique_dir(output_root / base_name)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_summary(
    *,
    status: str,
    started_at: str,
    input_path: Path,
    output_dir: Path,
    run_name: str,
    source_mode: str,
    cleanup_intermediate_audio: bool,
    intermediate_audio_path: Path | None,
    settings: dict[str, Any],
    config_path: Path | None,
    context_path: Path | None,
) -> dict[str, Any]:
    return {
        "status": status,
        "started_at": started_at,
        "finished_at": None,
        "language": "ru",
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "run_name": run_name,
        "source_mode": source_mode,
        "cleanup_intermediate_audio": cleanup_intermediate_audio,
        "intermediate_audio": {
            "path": str(intermediate_audio_path) if intermediate_audio_path else None,
            "deleted_after_success": False,
        },
        "config_path": str(config_path) if config_path else None,
        "context_path": str(context_path) if context_path else None,
        "settings": settings,
        "artifacts": {},
        "error": None,
    }


def build_artifacts_map(output_dir: Path) -> dict[str, str]:
    return {
        "segments_path": str(output_dir / "segments_with_generic_speakers.json"),
        "transcript_path": str(output_dir / "transcript_generic_speakers.txt"),
        "speaker_samples_path": str(output_dir / "speaker_samples.json"),
        "transcription_info_path": str(output_dir / "transcription_info.json"),
    }


def artifacts_ready(artifacts: dict[str, str]) -> bool:
    return all(Path(path).exists() for path in artifacts.values())


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    config_path = resolve_path(args.config) if args.config else None
    context_path, context_data = load_optional_json_object(
        pick_value(args.context_json, config, "context_json", "context_path"),
        "Context",
    )

    raw_input = pick_value(args.input, config, "input_path", "input")
    if not raw_input:
        raise SystemExit("Input file is required. Pass --input or set input_path in the config.")
    input_path = resolve_path(raw_input)
    if not input_path.exists():
        raise SystemExit(f"Input file was not found: {input_path}")

    num_speakers = pick_value(args.num_speakers, config, "num_speakers")
    if num_speakers is None:
        raise SystemExit("Number of speakers is required. Pass --num-speakers or set num_speakers in the config.")
    if int(num_speakers) <= 0:
        raise SystemExit("Number of speakers must be a positive integer.")
    num_speakers = int(num_speakers)

    output_root = resolve_path(pick_value(args.output_root, config, "output_root", default=default_output_root()))
    output_root.mkdir(parents=True, exist_ok=True)

    pydeps_path = resolve_path(pick_value(args.pydeps, config, "pydeps", default=default_pydeps_path()))
    if not pydeps_path.exists():
        raise SystemExit(f"Dependency bundle was not found: {pydeps_path}")

    ffmpeg_pydeps = resolve_path(
        pick_value(args.ffmpeg_python_path, config, "ffmpeg_python_path", default=default_ffmpeg_pydeps_path())
    )
    cache_dir = resolve_path(pick_value(args.cache_dir, config, "cache_dir", default=default_cache_dir()))
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = resolve_model(str(pick_value(args.model, config, "model", default=default_model_reference())))
    device = str(pick_value(args.device, config, "device", default="cuda"))
    compute_type = str(pick_value(args.compute_type, config, "compute_type", default="float16"))
    vad_mode = str(pick_value(args.vad_mode, config, "vad_mode", default="off"))
    threads = int(pick_value(args.threads, config, "threads", default=0))
    beam_size = int(pick_value(args.beam_size, config, "beam_size", default=8))
    best_of = int(pick_value(args.best_of, config, "best_of", default=8))
    manual_initial_prompt = str(pick_value(args.initial_prompt, config, "initial_prompt", default=""))
    context_prompt = build_context_prompt(context_data)
    initial_prompt = combine_prompts(manual_initial_prompt, context_prompt)

    cleanup_intermediate_audio = bool(config.get("cleanup_intermediate_audio", True))
    if args.keep_intermediate_audio:
        cleanup_intermediate_audio = False

    output_dir = build_run_dir(output_root, pick_value(args.run_name, config, "run_name"), input_path)
    output_dir.mkdir(parents=True, exist_ok=False)

    extract_audio = should_extract_audio(input_path)
    source_mode = "extract_to_flac" if extract_audio else "direct_audio"
    intermediate_audio_path = output_dir / f"{input_path.stem}.flac" if extract_audio else None
    artifacts = build_artifacts_map(output_dir)

    settings = {
        "transcriber_script": str((WORKSPACE_ROOT / "scripts" / "transcribe_audio_local.py").resolve()),
        "python_executable": sys.executable,
        "pydeps": str(pydeps_path),
        "ffmpeg_python_path": str(ffmpeg_pydeps),
        "cache_dir": str(cache_dir),
        "model": model,
        "device": device,
        "compute_type": compute_type,
        "threads": threads,
        "vad_mode": vad_mode,
        "beam_size": beam_size,
        "best_of": best_of,
        "context_json": str(context_path) if context_path else None,
        "initial_prompt": initial_prompt,
    }

    started_at = datetime.now().isoformat(timespec="seconds")
    summary_path = output_dir / "run_summary.json"
    summary = build_summary(
        status="running",
        started_at=started_at,
        input_path=input_path,
        output_dir=output_dir,
        run_name=output_dir.name,
        source_mode=source_mode,
        cleanup_intermediate_audio=cleanup_intermediate_audio,
        intermediate_audio_path=intermediate_audio_path,
        settings=settings,
        config_path=config_path,
        context_path=context_path,
    )
    write_json(summary_path, summary)

    transcriber_script = WORKSPACE_ROOT / "scripts" / "transcribe_audio_local.py"
    if not transcriber_script.exists():
        summary["status"] = "failed"
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        summary["error"] = f"Transcriber script was not found: {transcriber_script}"
        write_json(summary_path, summary)
        raise SystemExit(summary["error"])

    if extract_audio and not ffmpeg_pydeps.exists():
        summary["status"] = "failed"
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        summary["error"] = f"FFmpeg helper bundle was not found: {ffmpeg_pydeps}"
        write_json(summary_path, summary)
        raise SystemExit(summary["error"])

    command = [
        sys.executable,
        str(transcriber_script),
        "--input-audio",
        str(intermediate_audio_path if intermediate_audio_path else input_path),
        "--output-dir",
        str(output_dir),
        "--pydeps",
        str(pydeps_path),
        "--cache-dir",
        str(cache_dir),
        "--language",
        "ru",
        "--model",
        model,
        "--num-speakers",
        str(num_speakers),
        "--vad-mode",
        vad_mode,
        "--device",
        device,
        "--compute-type",
        compute_type,
        "--threads",
        str(threads),
        "--beam-size",
        str(beam_size),
        "--best-of",
        str(best_of),
    ]
    if initial_prompt:
        command.extend(["--initial-prompt", initial_prompt])
    if extract_audio:
        command.extend(
            [
                "--input-media",
                str(input_path),
                "--ffmpeg-python-path",
                str(ffmpeg_pydeps),
            ]
        )

    print(f"[launcher] Input: {input_path}", flush=True)
    print(f"[launcher] Output directory: {output_dir}", flush=True)
    print(f"[launcher] Source mode: {source_mode}", flush=True)
    print(f"[launcher] Participants: {num_speakers}", flush=True)
    print(f"[launcher] Model: {model}", flush=True)
    print(f"[launcher] Device hint: {device} / {compute_type}", flush=True)
    if context_path:
        print(f"[launcher] Context JSON: {context_path}", flush=True)

    transcriber_exit_code = 0
    warning_message = ""
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        transcriber_exit_code = exc.returncode
        if artifacts_ready(artifacts):
            warning_message = (
                "Transcriber returned a non-zero exit code after writing complete outputs; "
                f"treating the run as successful. Exit code: {exc.returncode}"
            )
            print(f"[launcher] Warning: {warning_message}", flush=True)
        else:
            summary["status"] = "failed"
            summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
            summary["artifacts"] = artifacts
            summary["error"] = f"Transcriber exited with code {exc.returncode}"
            write_json(summary_path, summary)
            return exc.returncode
    except Exception as exc:
        summary["status"] = "failed"
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        summary["artifacts"] = artifacts
        summary["error"] = str(exc)
        write_json(summary_path, summary)
        raise

    actual_run_info: dict[str, Any] | None = None
    transcription_info_path = output_dir / "transcription_info.json"
    if transcription_info_path.exists():
        actual_run_info = json.loads(transcription_info_path.read_text(encoding="utf-8-sig"))

    deleted_after_success = False
    if extract_audio and cleanup_intermediate_audio and intermediate_audio_path and intermediate_audio_path.exists():
        intermediate_audio_path.unlink()
        deleted_after_success = True
        print(f"[launcher] Deleted intermediate audio: {intermediate_audio_path}", flush=True)

    summary["status"] = "success"
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    summary["artifacts"] = artifacts
    summary["intermediate_audio"]["deleted_after_success"] = deleted_after_success
    if actual_run_info is not None:
        summary["transcription_info"] = actual_run_info
    if transcriber_exit_code:
        summary["transcriber_exit_code"] = transcriber_exit_code
    if warning_message:
        summary["warning"] = warning_message
    write_json(summary_path, summary)

    print(
        json.dumps(
            {
                "status": summary["status"],
                "output_dir": summary["output_dir"],
                "transcript_path": artifacts["transcript_path"],
                "segments_path": artifacts["segments_path"],
                "speaker_samples_path": artifacts["speaker_samples_path"],
                "summary_path": str(summary_path),
                "intermediate_audio_deleted": deleted_after_success,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
