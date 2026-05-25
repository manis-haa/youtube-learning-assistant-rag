# AI-Powered YouTube Learning Assistant

A local RAG-based learning assistant that turns YouTube transcripts into interactive Q&A, structured notes, and MCQs. The app uses semantic search with FAISS and Sentence Transformers, then uses a local Ollama LLM for zero-cost answer, notes, and quiz generation.

## Features

- Fetch transcripts from YouTube video URLs
- Clean and chunk transcript text
- Generate embeddings using Sentence Transformers
- Store transcript chunks in a FAISS vector index
- Retrieve relevant context for user questions
- Generate local AI answers using Ollama
- Generate structured study notes
- Generate MCQs with answers and explanations
- Maintain Q&A chat history during a session
- Choose output language: English or same as transcript
- Fall back to extractive answers if Ollama is unavailable

## Tech Stack

- Python
- Streamlit
- YouTube Transcript API
- Sentence Transformers
- FAISS
- Ollama
- Llama 3.2

## Architecture

```text
YouTube URL
   |
   v
Transcript Extraction
   |
   v
Cleaning and Chunking
   |
   v
Sentence Transformer Embeddings
   |
   v
FAISS Vector Index
   |
   v
Semantic Retrieval
   |
   v
Ollama Local LLM
   |
   +--> Q&A
   +--> Structured Notes
   +--> MCQs
```

## Project Structure

```text
youtube-learning-assistant/
  app.py
  requirements.txt
  README.md
  .env.example
  src/
    chunking.py
    config.py
    embeddings.py
    notes.py
    ollama_client.py
    prompts.py
    quiz.py
    rag.py
    transcript.py
    vector_store.py
  data/
    indexes/
    transcripts/
```

## Setup

### 1. Clone or open the project

```powershell
cd youtube-learning-assistant
```

### 2. Install Python dependencies

```powershell
pip install -r requirements.txt
```

If PyTorch-related dependencies are missing, install torchvision:

```powershell
pip install torchvision
```

### 3. Install Ollama

Download Ollama for Windows:

https://ollama.com/download/windows

After installation, verify it:

```powershell
ollama --version
```

### 4. Download the local LLM

```powershell
ollama pull llama3.2
```

Optional test:

```powershell
ollama run llama3.2
```

Type `/bye` to exit the Ollama chat.

### 5. Run the app

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## How It Works

1. The user enters a YouTube URL.
2. The app extracts the video ID and fetches the transcript.
3. Transcript text is cleaned and split into overlapping chunks.
4. Each chunk is converted into an embedding using Sentence Transformers.
5. FAISS stores the chunk embeddings for fast similarity search.
6. For a question, the app retrieves the most relevant chunks.
7. Ollama receives the retrieved context and generates an answer using only that context.
8. Notes and MCQs are generated from transcript content using local AI.

## Usage

1. Start the Streamlit app.
2. Paste a YouTube video URL.
3. Click **Fetch transcript**.
4. Use:
   - **Q&A** to ask questions about the video
   - **Notes** to generate study notes
   - **MCQs** to generate quiz questions
   - **Transcript** to inspect the fetched transcript

## Screenshots

### Home and Status

![Home screen with local AI status](screenshots/home.png)

### Q&A

![Question answering with retrieved context](screenshots/qa.png)

### Structured Notes

![Generated structured notes](screenshots/notes.png)

### MCQs

![Generated MCQs](screenshots/mcqs.png)

## Limitations

- The app depends on YouTube transcripts being available.
- Local AI generation can be slow on laptops.
- Ollama must be installed and running for best answer quality.
- Streamlit Cloud does not easily support running Ollama in the background.
- Current deployment is designed for local execution.

## Future Improvements

- Save transcript and FAISS indexes for reuse
- Add downloadable notes and quiz files
- Add model selector for speed vs quality
- Add persistent chat history
- Add cloud LLM option for hosted deployment
- Add React + FastAPI version for production-style architecture

## Resume Description

Built an AI-powered YouTube Learning Assistant using Retrieval-Augmented Generation. The system extracts YouTube transcripts, chunks and embeds them using Sentence Transformers, stores vectors in FAISS for semantic retrieval, and uses a local Ollama LLM to generate context-aware answers, structured notes, and MCQs without paid API usage.
