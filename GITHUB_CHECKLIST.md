# GitHub Publishing Checklist

## Before Uploading

- Confirm the app runs with `streamlit run app.py`
- Confirm Ollama is installed and `ollama pull llama3.2` has completed
- Test one YouTube video with transcript
- Test Q&A, Notes, MCQs, and Transcript tabs
- Confirm screenshots are visible in `README.md`

## Suggested Repository Details

Repository name:

```text
youtube-learning-assistant-rag
```

Short description:

```text
AI-powered YouTube learning assistant using RAG, FAISS, Sentence Transformers, Streamlit, and local Ollama LLMs.
```

Topics:

```text
rag, streamlit, faiss, sentence-transformers, ollama, youtube-transcript, ai-learning-assistant, python
```

## Demo Video Outline

1. Paste a YouTube URL
2. Fetch transcript
3. Ask a question in Q&A
4. Generate notes
5. Generate MCQs
6. Show sidebar status and README

## Important Deployment Note

This version is designed for local execution because Ollama runs on the user's machine. For hosted deployment, replace the local Ollama client with a hosted LLM API or deploy a backend server that can run Ollama.
