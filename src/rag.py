"""Free extractive RAG orchestration for question answering."""

import re

from src.ollama_client import OllamaError, generate_with_ollama
from src.vector_store import SearchResult


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def _keywords(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {word for word in words if len(word) > 2 and word not in STOPWORDS}


def _text_windows(text: str, question_keywords: set[str], window_size: int = 45) -> list[str]:
    words = text.split()
    if not words:
        return []

    windows = []
    lowered_words = [re.sub(r"[^a-zA-Z0-9]", "", word).lower() for word in words]

    for index, word in enumerate(lowered_words):
        if word not in question_keywords:
            continue

        start = max(index - 18, 0)
        end = min(start + window_size, len(words))
        start = max(end - window_size, 0)
        windows.append(" ".join(words[start:end]))

    if not windows:
        windows.append(" ".join(words[:window_size]))

    return windows


def answer_question(
    question: str,
    search_results: list[SearchResult],
    output_language: str = "English",
) -> str:
    """Answer a question using Ollama when available, otherwise extractive context."""
    if not search_results:
        return "No relevant transcript context was found for this question."

    top_results = search_results[:3]
    context = "\n\n".join(
        f"Chunk {result.rank}:\n{result.chunk}" for result in top_results
    )
    prompt = f"""
You are a YouTube learning assistant.
Your job is to answer using ONLY the transcript context below.
Do not use outside knowledge.
Do not repeat full transcript chunks.
If the transcript context does not contain the answer, say:
"The transcript context does not provide enough information to answer this."
Write the final response in {output_language}.

Question:
{question}

Transcript context:
{context}

Return the answer in this format:
### Answer
Direct answer in 2-4 sentences.

### Key Points
- bullet point
- bullet point

### Source
Mention the useful chunk numbers only.
"""

    try:
        return generate_with_ollama(prompt)
    except OllamaError:
        pass

    question_keywords = _keywords(question)
    candidates = []

    for result in search_results:
        for window in _text_windows(result.chunk, question_keywords):
            window_keywords = _keywords(window)
            keyword_overlap = len(question_keywords & window_keywords)
            score = (keyword_overlap * 2) + result.score
            candidates.append((score, result.rank, window))

    if not candidates:
        best_chunk = search_results[0].chunk
        return (
            "### Short Answer\n\n"
            "I found the closest transcript section, but could not isolate a cleaner answer.\n\n"
            "### Best Matching Context\n\n"
            f"{best_chunk[:900]}"
        )

    candidates.sort(key=lambda item: item[0], reverse=True)

    selected = []
    seen = set()
    for _, rank, sentence in candidates:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        selected.append((rank, sentence))
        if len(selected) == 4:
            break

    strongest_context = selected[0][1]
    key_points = "\n".join(
        f"- {window} _(source chunk {rank})_" for rank, window in selected
    )

    return (
        "### Short Answer\n\n"
        f"{strongest_context}\n\n"
        "### Key Transcript Evidence\n\n"
        f"{key_points}\n\n"
        "### Note\n\n"
        "This is a free extractive answer. It selects the most relevant transcript text "
        "instead of using a paid LLM to rewrite the response."
    )
