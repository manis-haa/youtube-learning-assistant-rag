import streamlit as st

from src.chunking import chunk_text
from src.embeddings import load_embedding_model
from src.notes import generate_notes
from src.ollama_client import is_ollama_available
from src.quiz import generate_mcqs
from src.rag import answer_question
from src.transcript import TranscriptError, extract_video_id, fetch_transcript
from src.vector_store import build_index, search_index


st.set_page_config(
    page_title="YouTube Learning Assistant",
    page_icon="YT",
    layout="wide",
)

st.title("AI-Powered YouTube Learning Assistant")


@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


youtube_url = st.text_input("YouTube video URL")
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "video_id" not in st.session_state:
    st.session_state.video_id = ""
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "search_results" not in st.session_state:
    st.session_state.search_results = []
if "answer" not in st.session_state:
    st.session_state.answer = ""
if "notes" not in st.session_state:
    st.session_state.notes = ""
if "mcqs" not in st.session_state:
    st.session_state.mcqs = []
if "answer_cache" not in st.session_state:
    st.session_state.answer_cache = {}
if "notes_cache" not in st.session_state:
    st.session_state.notes_cache = {}
if "mcq_cache" not in st.session_state:
    st.session_state.mcq_cache = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Controls")
    output_language = st.selectbox(
        "Output language",
        ["English", "Same as transcript"],
        index=0,
    )
    st.caption("Local AI uses Ollama. First generation can take time on laptops.")

    st.header("Status")
    if is_ollama_available():
        st.success("Ollama ready")
    else:
        st.warning("Ollama not detected")

    if st.session_state.transcript:
        st.success("Transcript loaded")
        st.write(f"Words: {len(st.session_state.transcript.split())}")
        st.write(f"Chunks: {len(st.session_state.chunks)}")
    else:
        st.info("No transcript loaded")

    if st.session_state.vector_store:
        st.success("FAISS index ready")
    else:
        st.info("Search index not built")

if st.button("Fetch transcript", type="primary", disabled=not youtube_url):
    try:
        with st.spinner("Fetching transcript and building search index..."):
            transcript = fetch_transcript(youtube_url)
            chunks = chunk_text(transcript, chunk_size=220, overlap=45)
            model = get_embedding_model()
            st.session_state.video_id = extract_video_id(youtube_url)
            st.session_state.transcript = transcript
            st.session_state.chunks = chunks
            st.session_state.vector_store = build_index(model, chunks)
            st.session_state.search_results = []
            st.session_state.answer = ""
            st.session_state.notes = ""
            st.session_state.mcqs = []
            st.session_state.answer_cache = {}
            st.session_state.notes_cache = {}
            st.session_state.mcq_cache = {}
            st.session_state.chat_history = []
        st.success("Transcript fetched and semantic search index built.")
    except TranscriptError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Could not build the search index: {error}")

tabs = st.tabs(["Q&A", "Notes", "MCQs", "Transcript"])

with tabs[0]:
    st.subheader("Ask questions")
    question = st.text_input(
        "Question",
        placeholder="What is this video about?",
        disabled=not st.session_state.vector_store,
    )
    answer_button = st.button(
        "Answer with local AI",
        disabled=not question or not st.session_state.vector_store,
    )

    if answer_button:
        cache_key = (question.strip().lower(), output_language)
        if cache_key in st.session_state.answer_cache:
            st.session_state.answer, st.session_state.search_results = (
                st.session_state.answer_cache[cache_key]
            )
        else:
            with st.spinner("Searching transcript and generating a short local AI answer..."):
                st.session_state.search_results = search_index(
                    st.session_state.vector_store,
                    question,
                    top_k=3,
                )
                if "free extractive answer" in st.session_state.answer.lower():
                    st.warning("Ollama was unavailable, so the app used fallback transcript extraction.")
                st.session_state.answer = answer_question(
                    question,
                    st.session_state.search_results,
                    output_language=output_language,
                )
                st.session_state.answer_cache[cache_key] = (
                    st.session_state.answer,
                    st.session_state.search_results,
                )
        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": st.session_state.answer,
            }
        )

    if st.session_state.answer:
        st.markdown("#### Answer")
        st.markdown(st.session_state.answer)

    if st.session_state.chat_history:
        st.markdown("#### Chat History")
        for index, item in enumerate(reversed(st.session_state.chat_history), start=1):
            with st.expander(f"Q{len(st.session_state.chat_history) - index + 1}: {item['question']}"):
                st.markdown(item["answer"])

        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.session_state.answer = ""

    if st.session_state.search_results:
        st.caption("Most relevant transcript chunks")
        for result in st.session_state.search_results:
            with st.expander(f"Result {result.rank} | score {result.score:.3f}"):
                st.write(result.chunk)
    elif not st.session_state.vector_store:
        st.caption("Fetch a transcript first. Semantic search will appear here.")

with tabs[1]:
    st.subheader("Structured notes")
    notes_detail = st.radio(
        "Notes detail",
        ["Brief", "Detailed"],
        horizontal=True,
        disabled=not st.session_state.transcript,
    )
    notes_button = st.button(
        "Generate notes",
        disabled=not st.session_state.transcript,
    )

    if notes_button:
        cache_key = (notes_detail, output_language)
        if cache_key in st.session_state.notes_cache:
            st.session_state.notes = st.session_state.notes_cache[cache_key]
        else:
            with st.spinner("Generating notes with local AI. Brief mode is faster."):
                st.session_state.notes = generate_notes(
                    st.session_state.transcript,
                    detail_level=notes_detail,
                    output_language=output_language,
                )
                st.session_state.notes_cache[cache_key] = st.session_state.notes

    if st.session_state.notes:
        st.markdown(st.session_state.notes)
    else:
        st.caption("Fetch a transcript first, then generate notes here.")

with tabs[2]:
    st.subheader("Practice MCQs")
    mcq_count = st.slider(
        "Number of questions",
        min_value=3,
        max_value=10,
        value=3,
        disabled=not st.session_state.transcript,
    )
    mcq_button = st.button(
        "Generate MCQs",
        disabled=not st.session_state.transcript,
    )

    if mcq_button:
        cache_key = (mcq_count, output_language)
        if cache_key in st.session_state.mcq_cache:
            st.session_state.mcqs = st.session_state.mcq_cache[cache_key]
        else:
            with st.spinner("Generating MCQs with local AI..."):
                st.session_state.mcqs = generate_mcqs(
                    st.session_state.transcript,
                    count=mcq_count,
                    output_language=output_language,
                )
                st.session_state.mcq_cache[cache_key] = st.session_state.mcqs

    if st.session_state.mcqs:
        for index, mcq in enumerate(st.session_state.mcqs, start=1):
            st.markdown(f"#### Question {index}")
            st.write(mcq.question)
            selected = st.radio(
                "Choose an answer",
                mcq.options,
                key=f"mcq_{index}",
            )
            if st.button("Check answer", key=f"check_mcq_{index}"):
                if selected == mcq.answer:
                    st.success("Correct.")
                else:
                    st.error(f"Incorrect. Correct answer: {mcq.answer}")
                st.caption(mcq.explanation)
    else:
        st.caption("Fetch a transcript first, then generate MCQs here.")

with tabs[3]:
    st.subheader("Transcript")
    if st.session_state.transcript:
        st.caption(
            f"Video ID: {st.session_state.video_id} | "
            f"{len(st.session_state.transcript.split())} words | "
            f"{len(st.session_state.chunks)} chunks prepared"
        )
        with st.expander("View fetched transcript", expanded=True):
            st.text_area(
                "Fetched transcript",
                st.session_state.transcript,
                height=420,
            )
    else:
        st.caption("Transcript text will appear here after extraction.")
