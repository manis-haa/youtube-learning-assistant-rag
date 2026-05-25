"""Free MCQ generation from transcript text."""

import re
from dataclasses import dataclass

from src.ollama_client import OllamaError, generate_json_with_ollama


STOPWORDS = {
    "about",
    "after",
    "also",
    "because",
    "before",
    "being",
    "between",
    "could",
    "every",
    "first",
    "from",
    "have",
    "into",
    "like",
    "more",
    "most",
    "other",
    "should",
    "some",
    "such",
    "than",
    "that",
    "their",
    "there",
    "these",
    "they",
    "this",
    "through",
    "when",
    "where",
    "which",
    "with",
    "would",
    "your",
}


@dataclass
class MCQ:
    question: str
    options: list[str]
    answer: str
    explanation: str


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _candidate_terms(text: str) -> list[str]:
    terms = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{4,}\b", text)
    cleaned = []
    seen = set()

    for term in terms:
        normalized = term.lower()
        if normalized in STOPWORDS or normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(term)

    return cleaned


def _windows(words: list[str], size: int = 34) -> list[str]:
    return [
        " ".join(words[start : start + size])
        for start in range(0, len(words), size)
        if len(words[start : start + size]) >= 18
    ]


def _make_options(answer: str, distractors: list[str]) -> list[str]:
    options = [answer]

    for distractor in distractors:
        if distractor.lower() == answer.lower():
            continue
        if distractor not in options:
            options.append(distractor)
        if len(options) == 4:
            break

    while len(options) < 4:
        options.append(f"Option {len(options) + 1}")

    return sorted(options, key=str.lower)


def generate_mcqs(
    transcript: str,
    count: int = 3,
    output_language: str = "English",
) -> list[MCQ]:
    """Generate MCQs from transcript context."""
    transcript = _clean_text(transcript)
    if not transcript:
        return []

    prompt = f"""
Create {count} meaningful multiple-choice questions from this YouTube transcript.

Rules:
- Use only the transcript content.
- Write all questions, options, answers, and explanations in {output_language}.
- Do not use outside facts.
- Questions should test understanding, not random missing words.
- Each question must have exactly 4 options.
- Exactly one option must be correct.
- Include a one-sentence explanation.
- Keep each question short.
- Avoid "all of the above" and "none of the above".
- Return only a JSON list. No markdown.

JSON schema:
[
  {{
    "question": "Question text?",
    "options": ["A", "B", "C", "D"],
    "answer": "Correct option text",
    "explanation": "Why this answer is correct"
  }}
]

Transcript:
{transcript[:5000]}
"""

    try:
        data = generate_json_with_ollama(prompt)
        mcqs = []
        for item in data[:count]:
            options = item.get("options", [])
            answer = item.get("answer", "")
            if len(options) != 4 or answer not in options:
                continue
            mcqs.append(
                MCQ(
                    question=item.get("question", ""),
                    options=options,
                    answer=answer,
                    explanation=item.get("explanation", ""),
                )
            )
        if mcqs:
            return mcqs
    except OllamaError:
        pass

    words = transcript.split()
    all_terms = _candidate_terms(transcript)
    questions = []
    used_answers = set()

    for window in _windows(words):
        terms = _candidate_terms(window)
        if not terms:
            continue

        answer = terms[0]
        if answer.lower() in used_answers:
            continue

        used_answers.add(answer.lower())
        question_text = window.replace(answer, "________", 1)
        distractors = [term for term in all_terms if term.lower() != answer.lower()]
        options = _make_options(answer, distractors)

        questions.append(
            MCQ(
                question=f"Fill in the blank: {question_text}",
                options=options,
                answer=answer,
                explanation=f"The transcript section directly mentions '{answer}' in this context.",
            )
        )

        if len(questions) == count:
            break

    return questions
