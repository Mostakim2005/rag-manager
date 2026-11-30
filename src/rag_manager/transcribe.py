"""Groq Whisper v3 audio/video transcription pipeline with ffmpeg chunking."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from rag_manager.connectors.books import chunk_text, compute_file_sha256
from rag_manager.xref import ArtifactPayload, ChunkInput, SourceApp, slugify

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_WHISPER_MODEL = "whisper-large-v3"
MAX_DIRECT_UPLOAD_BYTES = 24 * 1024 * 1024  # Safely under Groq's 25 MB limit
SUPPORTED_MEDIA_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus", ".webm", ".mp4", ".mkv", ".mov"}
)


class TranscriptionUnavailableError(RuntimeError):
    """Raised when GROQ_API_KEY, ffmpeg, or Groq Whisper API is unavailable."""


def find_ffmpeg_binary(name: str = "ffmpeg") -> Path | None:
    """Locate ffmpeg/ffprobe on PATH or in %USERPROFILE%\\.local\\bin."""
    found = shutil.which(name)
    if found:
        return Path(found)
    exe_name = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    candidate = Path.home() / ".local" / "bin" / exe_name
    return candidate if candidate.is_file() else None


def _fmt_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


def _prepare_audio_segments(
    media_path: Path,
    work_dir: Path,
    *,
    segment_seconds: int = 600,
) -> list[tuple[Path, float]]:
    """Split or transcode large/video files into <=24 MB mono MP3 segments using ffmpeg."""
    is_audio = media_path.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus"}
    if is_audio and media_path.stat().st_size <= MAX_DIRECT_UPLOAD_BYTES:
        return [(media_path, 0.0)]

    ffmpeg = find_ffmpeg_binary("ffmpeg")
    if ffmpeg is None:
        raise TranscriptionUnavailableError(
            "ffmpeg.exe not found on PATH or in %USERPROFILE%\\.local\\bin"
        )

    pattern = work_dir / "seg_%03d.mp3"
    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        str(pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise TranscriptionUnavailableError(
            f"ffmpeg audio segmentation failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    seg_files = sorted(work_dir.glob("seg_*.mp3"))
    if not seg_files:
        raise TranscriptionUnavailableError("ffmpeg produced no audio segments")
    return [(seg, float(i * segment_seconds)) for i, seg in enumerate(seg_files)]


def transcribe_media_file(
    media_path: Path,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_WHISPER_MODEL,
    source_app: SourceApp = "gaussboard",
    xref_override: str | None = None,
    language: str | None = None,
    segment_seconds: int = 600,
    client: httpx.Client | None = None,
) -> ArtifactPayload:
    """Transcribe an audio/video file via Groq Whisper v3 into timestamped RAG chunks."""
    resolved = media_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Media file not found: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
        raise ValueError(f"Unsupported media extension: {resolved.suffix}")

    resolved_key = (api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")).strip()
    if not resolved_key:
        raise TranscriptionUnavailableError("GROQ_API_KEY environment variable is not set")

    title = resolved.stem
    digest = compute_file_sha256(resolved)
    path_hash = hashlib.sha256(str(resolved).lower().encode("utf-8")).hexdigest()[:8]
    xref_id = (
        xref_override.strip()
        if isinstance(xref_override, str) and xref_override.strip()
        else f"xref_media_{slugify(title, max_len=34)}_{path_hash}"
    )

    owns_client = client is None
    http_client = client or httpx.Client(timeout=180.0)
    cues: list[str] = []
    segment_count = 0

    try:
        with tempfile.TemporaryDirectory(prefix="rag_whisper_") as tmp:
            segments = _prepare_audio_segments(
                resolved,
                Path(tmp),
                segment_seconds=segment_seconds,
            )
            segment_count = len(segments)
            for seg_path, offset_sec in segments:
                data: dict[str, Any] = {
                    "model": model,
                    "response_format": "verbose_json",
                }
                if language:
                    data["language"] = language
                with seg_path.open("rb") as fh:
                    files = {"file": (seg_path.name, fh, "audio/mpeg")}
                    try:
                        resp = http_client.post(
                            GROQ_TRANSCRIPTION_URL,
                            headers={"Authorization": f"Bearer {resolved_key}"},
                            data=data,
                            files=files,
                        )
                        resp.raise_for_status()
                    except httpx.HTTPError as exc:
                        raise TranscriptionUnavailableError(
                            f"Groq Whisper request failed: {exc}"
                        ) from exc

                payload = resp.json()
                raw_segs = payload.get("segments")
                if isinstance(raw_segs, list) and raw_segs:
                    for seg in raw_segs:
                        if not isinstance(seg, dict):
                            continue
                        text = " ".join(str(seg.get("text", "")).split())
                        if not text:
                            continue
                        start = offset_sec + float(seg.get("start", 0.0))
                        end = offset_sec + float(seg.get("end", start))
                        cues.append(f"[{_fmt_ts(start)} -> {_fmt_ts(end)}] {text}")
                else:
                    text = " ".join(str(payload.get("text", "")).split())
                    if text:
                        cues.append(f"[{_fmt_ts(offset_sec)}] {text}")
    finally:
        if owns_client:
            http_client.close()

    body = "\n".join(cues) if cues else title
    chunks = [
        ChunkInput(chunk_index=i, modality="text", text_content=piece, chapter=title)
        for i, piece in enumerate(chunk_text(body))
    ]
    return ArtifactPayload(
        xref_id=xref_id,
        source_app=source_app,
        source_uri=resolved.as_uri(),
        title=title,
        author="groq-whisper",
        file_path=resolved,
        content_hash=digest,
        chunks=chunks,
        metadata={
            "format": resolved.suffix.lstrip(".").upper(),
            "whisper_model": model,
            "audio_segments": segment_count,
            "cue_count": len(cues),
        },
    )
