#!/usr/bin/env python3
"""
Transcribe the audio from a video file.

Default backend:
  - faster-whisper (recommended for speed and lower memory use)

Usage:
  python3 transcribe_video.py /path/to/video.mp4
  python3 transcribe_video.py /path/to/video.mp4 --model small --output transcript.txt
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe the audio track of a video.")
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument(
        "--model",
        default="small",
        help="Whisper model size for faster-whisper (tiny, base, small, medium, large-v3, distil-large-v3, etc.)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Inference device. Use 'cuda' if you have a supported NVIDIA GPU.",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="faster-whisper compute type (for example: int8, float16, int8_float16).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language hint, for example en, ur, es. Leave blank for auto-detection.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the transcript to this file instead of stdout.",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Include timestamps for each segment in the output.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the extracted audio file instead of deleting it.",
    )
    return parser.parse_args()


def require_tool(module_name: str, pip_name: str) -> None:
    try:
        __import__(module_name)
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency: {pip_name}\n"
            f"Install it with:\n  python3 -m pip install {pip_name}\n"
        ) from exc


def extract_audio(video_path: Path, audio_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise SystemExit(
            "ffmpeg was not found on your system.\n"
            "Install it first, for example on Ubuntu/Debian:\n"
            "  sudo apt install ffmpeg\n"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"ffmpeg failed while extracting audio from {video_path}") from exc


def format_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def main() -> int:
    args = parse_args()

    if not args.video.exists():
        raise SystemExit(f"Input video not found: {args.video}")

    require_tool("faster_whisper", "faster-whisper")
    from faster_whisper import WhisperModel

    with tempfile.TemporaryDirectory(prefix="video_transcriber_") as tmpdir:
        audio_path = Path(tmpdir) / "audio.wav"
        extract_audio(args.video, audio_path)

        compute_type = args.compute_type
        if compute_type is None:
            compute_type = "float16" if args.device == "cuda" else "int8"

        model = WhisperModel(args.model, device=args.device, compute_type=compute_type)
        segments, info = model.transcribe(
            str(audio_path),
            language=args.language,
            vad_filter=True,
        )

        lines = []
        if args.language is None:
            lines.append(f"# Detected language: {info.language} (probability {info.language_probability:.2f})")

        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            if args.timestamps:
                lines.append(f"[{format_timestamp(segment.start)} -> {format_timestamp(segment.end)}] {text}")
            else:
                lines.append(text)

        output_text = "\n".join(lines).strip() + "\n"

        if args.output:
            args.output.write_text(output_text, encoding="utf-8")
        else:
            sys.stdout.write(output_text)

        if args.keep_audio:
            kept = Path.cwd() / audio_path.name
            kept.write_bytes(audio_path.read_bytes())
            sys.stderr.write(f"Kept extracted audio at {kept}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
