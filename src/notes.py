"""Free structured notes generation."""

import re

from src.ollama_client import OllamaError, generate_with_ollama


KEY_TERMS = {
    "important",
    "because",
    "therefore",
    "example",
    "first",
    "second",
    "finally",
    "means",
    "called",
    "used",
    "process",
    "method",
    "concept",
    "problem",
    "solution",
    "result",
    "difference",
    "advantage",
    "disadvantage",
}


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_windows(words: list[str], window_size: int = 140) -> list[str]:
    windows = []
    for start in range(0, len(words), window_size):
        window = " ".join(words[start : start + window_size]).strip()
        if window:
            windows.append(window)
    return windows


def _score_sentence(sentence: str) -> int:
    words = re.findall(r"[a-zA-Z0-9]+", sentence.lower())
    keyword_score = sum(1 for word in words if word in KEY_TERMS)
    length_score = 1 if 8 <= len(words) <= 35 else 0
    return keyword_score + length_score


def _best_points(section_text: str, max_points: int = 4) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", section_text)

    if len(sentences) <= 2:
        words = section_text.split()
        sentences = [
            " ".join(words[start : start + 28])
            for start in range(0, min(len(words), 112), 28)
        ]

    scored = []
    for sentence in sentences:
        sentence = _clean_text(sentence)
        if len(sentence.split()) < 6:
            continue
        scored.append((_score_sentence(sentence), sentence))

    scored.sort(key=lambda item: item[0], reverse=True)

    points = []
    seen = set()
    for _, sentence in scored:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        points.append(sentence)
        if len(points) == max_points:
            break

    return points


def generate_notes(
    transcript: str,
    detail_level: str = "Brief",
    output_language: str = "English",
) -> str:
    """Generate structured notes from transcript context."""
    transcript = _clean_text(transcript)
    if not transcript:
        return "No transcript available for notes generation."

    transcript_limit = 3500 if detail_level == "Brief" else 7000
    note_length = "concise" if detail_level == "Brief" else "more detailed"

    prompt = f"""
You are a study-notes generator.
Create {note_length} structured notes from this YouTube transcript.

Rules:
- Use only the transcript content.
- Write the notes in {output_language}.
- Do not add outside examples or facts.
- Keep it student-friendly.
- Include 3-5 short sections, bullet points, key definitions if any, and a quick revision section.
- Do not invent information.
- Prefer shorter notes over long paragraphs.
- Keep the total answer under 450 words for Brief mode.
- If the transcript is unclear, mention that the notes are based only on available transcript text.

Transcript:
{transcript[:transcript_limit]}

Return Markdown notes.
"""

    try:
        return generate_with_ollama(prompt)
    except OllamaError:
        pass

    words = transcript.split()
    sections = _split_windows(words)

    notes = [
        "# Structured Notes",
        "",
        "## Overview",
        f"- Transcript length: approximately {len(words)} words",
        f"- Study sections generated: {len(sections)}",
        "",
    ]

    for index, section in enumerate(sections[:8], start=1):
        points = _best_points(section)
        if not points:
            continue

        notes.append(f"## Section {index}")
        for point in points:
            notes.append(f"- {point}")
        notes.append("")

    notes.append("## Quick Revision")
    notes.append("- Review each section heading and explain the key points in your own words.")
    notes.append("- Use the Q&A tab to search for confusing concepts inside the transcript.")

    return "\n".join(notes)
