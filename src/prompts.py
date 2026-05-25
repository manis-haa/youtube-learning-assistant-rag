"""Prompt templates for notes, MCQs, and Q&A."""


QA_PROMPT = """
Use the transcript context to answer the question accurately.

Context:
{context}

Question:
{question}
"""

NOTES_PROMPT = """
Create structured study notes from the transcript context.

Context:
{context}
"""

MCQ_PROMPT = """
Create multiple-choice questions from the transcript context.

Context:
{context}
"""
