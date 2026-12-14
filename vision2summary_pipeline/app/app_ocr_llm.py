"""
App where image can be uploaded for ocr extraction with llm improvement.
"""


import sys
import streamlit as st
from pathlib import Path
import tempfile
import os

# Get the pipeline folder path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ocr_engines.reader_setup import paddleocr_reader
from ocr_engines.paddleocr_engine import run_paddleocr_pipeline
from evaluation.metrics import calculate_img_confidence
from llm.llm_setup import improve_ocr_with_llm, summarise_text
from config import QWEN

# Make the app title
st.title("Vision2Summary (OCR to LLM)")

# Make the upload file
uploaded_file = st.file_uploader("Upload an image", type = ["jpg", "jpeg", "png", "tif"])

# Check if there is an uploaded file
if uploaded_file:
    # Writes the uploaded file temporarily to disk
    with tempfile.NamedTemporaryFile(delete = False, suffix = Path(uploaded_file.name).suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    # Show the uploaded image
    st.image(uploaded_file, caption = "Uploaded image", use_column_width = True)

    # Get the ocr results
    with st.spinner("Performing OCR..."):
        ocr_result = run_paddleocr_pipeline(paddleocr_reader, tmp_path)

    # Show the extracted ocr text
    raw_text = ocr_result["full_text"]
    st.subheader("Extracted OCR Text (PaddleOCR)")
    st.write(raw_text)

    # Show ocr confidence
    confidence = calculate_img_confidence(ocr_result["lines"])
    st.metric("OCR Confidence", f"{confidence:.2%}")

    # Get the cleaned text
    with st.spinner("Cleaning OCR Text with LLM..."):
        cleaned_text = improve_ocr_with_llm(QWEN, tmp_path, raw_text)

    # Show the llm improvement of ocr text
    st.subheader("Cleaned OCR Text with LLM (QWEN)")
    st.write(cleaned_text)

    # Generate executive summary
    with st.spinner("Generating Executive Summary..."):
        summary = summarise_text(QWEN, cleaned_text)

    # Writes the executive summary
    st.subheader("Executive Summary")
    st.write(summary)

    # Delete the temporary image
    os.remove(tmp_path)