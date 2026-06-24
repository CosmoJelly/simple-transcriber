# Video Transcriber

## What it does

Extracts audio from a video file and transcribes it to text using `faster-whisper`.

## Install

```bash
python3 -m pip install -r requirements.txt
```

You also need `ffmpeg` installed on your system.

## Run

```bash
python3 transcribe_video.py /path/to/video.mp4
```

Examples:

```bash
python3 transcribe_video.py video.mp4 --model small --timestamps
python3 transcribe_video.py video.mp4 --output transcript.txt
python3 transcribe_video.py video.mp4 --language en
```

## Notes

- `faster-whisper` is a free, open-source Whisper reimplementation.
- It is generally faster and uses less memory than `openai/whisper`.
- For CPU-only use, `--compute-type int8` is usually a good default.
