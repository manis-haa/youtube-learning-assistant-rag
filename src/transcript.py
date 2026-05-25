"""Transcript extraction utilities."""

import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)


class TranscriptError(Exception):
    """Raised when a transcript cannot be extracted or fetched."""


def extract_video_id(youtube_url: str) -> str:
    """Extract a YouTube video ID from a standard YouTube URL."""
    value = youtube_url.strip()

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        return value

    parsed_url = urlparse(value)
    hostname = parsed_url.hostname or ""

    if hostname.endswith("youtu.be"):
        video_id = parsed_url.path.strip("/").split("/")[0]
    elif "youtube.com" in hostname:
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [""])[0]
        elif parsed_url.path.startswith(("/embed/", "/shorts/", "/live/")):
            video_id = parsed_url.path.strip("/").split("/")[1]
        else:
            video_id = ""
    else:
        video_id = ""

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise TranscriptError("Please enter a valid YouTube video URL.")

    return video_id


def clean_transcript_entries(entries) -> str:
    """Convert transcript entries from the API into readable plain text."""
    lines = []

    for entry in entries:
        if isinstance(entry, dict):
            text = entry.get("text", "")
        else:
            text = getattr(entry, "text", "")

        text = text.replace("\n", " ").strip()
        if text:
            lines.append(text)

    return " ".join(lines)


def fetch_transcript(youtube_url: str) -> str:
    """Fetch and return the transcript text for a YouTube video."""
    video_id = extract_video_id(youtube_url)

    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            entries = YouTubeTranscriptApi.get_transcript(
                video_id,
                languages=["en", "en-US", "en-GB", "hi"],
            )
        else:
            transcript_api = YouTubeTranscriptApi()
            entries = transcript_api.fetch(
                video_id,
                languages=["en", "en-US", "en-GB", "hi"],
            )
    except TranscriptsDisabled as exc:
        raise TranscriptError("Transcripts are disabled for this video.") from exc
    except NoTranscriptFound as exc:
        raise TranscriptError("No transcript was found for this video.") from exc
    except Exception as exc:
        raise TranscriptError(f"Could not fetch transcript: {exc}") from exc

    transcript = clean_transcript_entries(entries)

    if not transcript:
        raise TranscriptError("The transcript was fetched, but it is empty.")

    return transcript
