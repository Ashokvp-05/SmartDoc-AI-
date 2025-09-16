# app.py
import os, io, re, time
import logging
import gradio as gr
import PyPDF2, docx
import nltk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import yake
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import torch

logging.basicConfig(level=logging.INFO)
nltk.download("punkt", quiet=True)

# ------------- Config -------------
MODEL_NAME = "sshleifer/distilbart-cnn-12-6"   # small & reliable for Spaces
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"Device: {DEVICE}")

# ------------- Load model lazily to avoid startup time until needed -------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)

# ------------- Utilities -------------
def extract_text_from_pdf(path):
    text = []
    try:
        reader = PyPDF2.PdfReader(path)
        for page in reader.pages:
            p = page.extract_text()
            if p:
                text.append(p)
    except Exception:
        pass
    return "\n".join(text)

def extract_text_from_docx(path):
    try:
        doc = docx.Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception:
        return ""

def extract_text_from_txt(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""

def read_uploaded_file(uploaded):
    """
    Gradio usually passes a TemporaryFile-like object with .name attribute.
    This helper returns a local path and the extracted text.
    """
    path = None
    # uploaded can be a file-like object or a path string
    if hasattr(uploaded, "name"):
        path = uploaded.name
    elif isinstance(uploaded, str):
        path = uploaded
    elif isinstance(uploaded, dict) and "name" in uploaded:
        path = uploaded["name"]
    else:
        path = str(uploaded)

    ext = path.lower().split(".")[-1]
    if ext == "pdf":
        text = extract_text_from_pdf(path)
    elif ext == "docx":
        text = extract_text_from_docx(path)
    elif ext == "txt":
        text = extract_text_from_txt(path)
    else:
        text = ""
    return text

def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()

# ------------- Extractive (LexRank via sumy) -------------
def extractive_summary(text, n_sentences=5):
    if not text:
        return []
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LexRankSummarizer()
    summary = summarizer(parser.document, sentences_count=n_sentences)
    return [str(s).strip() for s in summary]

# ------------- Keywords (YAKE) -------------
def extract_keywords(text, top=8, ngram=2):
    if not text:
        return []
    kw = yake.KeywordExtractor(lan="en", n=ngram, top=top)
    keys = kw.extract_keywords(text)
    # return only keywords (string), preserve score if you want keys
    return [k for k, score in keys]

# ------------- Small chunking helper for abstractive summarizer -------------
def chunk_by_sentences(sentences, max_words=450):
    chunks, current, current_words = [], [], 0
    for s in sentences:
        w = len(s.split())
        if current_words + w > max_words and current:
            chunks.append(" ".join(current))
            current = [current[-1]] if current else []
            current_words = sum(len(x.split()) for x in current)
        current.append(s)
        current_words += w
    if current:
        chunks.append(" ".join(current))
    return chunks

def get_sentences(text):
    return nltk.tokenize.sent_tokenize(text)

# ------------- Abstractive summarization (chunking + combine) -------------
def abstractive_summarize(text, length="medium"):
    if not text:
        return ""
    # set length options
    if length == "short":
        min_len, max_len, chunk_words = 20, 60, 300
    elif length == "long":
        min_len, max_len, chunk_words = 60, 300, 700
    else:  # medium
        min_len, max_len, chunk_words = 40, 140, 450

    sents = get_sentences(text)
    chunks = chunk_by_sentences(sents, max_words=chunk_words)

    chunk_summaries = []
    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=1024)
        if DEVICE == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        summary_ids = model.generate(
            **inputs,
            num_beams=4,
            length_penalty=2.0,
            max_length=max_len,
            min_length=min_len,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
        chunk_summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
        chunk_summaries.append(chunk_summary)

    if len(chunk_summaries) > 1:
        combined = " ".join(chunk_summaries)
        inputs = tokenizer(combined, return_tensors="pt", truncation=True, max_length=1024)
        if DEVICE == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        summary_ids = model.generate(
            **inputs,
            num_beams=4,
            length_penalty=2.0,
            max_length=max_len,
            min_length=min_len,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
        final_summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return final_summary.strip()
    else:
        return chunk_summaries[0].strip()

# ------------- Main wrapper for Gradio -------------
def summarize_file(uploaded_file, abstr_length="medium", ext_sent_count=5, kw_top=8):
    try:
        text = read_uploaded_file(uploaded_file)
        text = clean_text(text)
        if not text:
            return "No text could be extracted from the uploaded file.", "", ""

        # Extractive
        extractive = extractive_summary(text, n_sentences=int(ext_sent_count))
        # Abstractive
        abstr = abstractive_summarize(text, length=abstr_length)
        # Keywords
        keywords = extract_keywords(text, top=int(kw_top), ngram=2)

        return abstr, "\n\n".join(extractive), ", ".join(keywords)
    except Exception as e:
        logging.exception("Error in summarize_file")
        return f"Error: {str(e)}", "Error", "Error"

# ------------- Gradio Interface -------------
title = "📄 SmartDoc — AI Document Summarizer"
description = "Upload a PDF / DOCX / TXT and get an abstractive summary, top extractive sentences, and keywords."

iface = gr.Interface(
    fn=summarize_file,
    inputs=[
        gr.File(label="Upload document (.pdf/.docx/.txt)"),
        gr.Radio(["short", "medium", "long"], label="Abstractive length", value="medium"),
        gr.Slider(minimum=1, maximum=12, value=5, step=1, label="Extractive sentences"),
        gr.Slider(minimum=1, maximum=20, value=8, step=1, label="Keywords to extract"),
    ],
    outputs=[gr.Textbox(label="Abstractive Summary"), gr.Textbox(label="Extractive Summary"), gr.Textbox(label="Keywords")],
    title=title,
    description=description,
    allow_flagging="never",
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
