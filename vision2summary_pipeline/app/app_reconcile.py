"""
App where image can be uploaded for ocr extraction reconciled with the llm's own text extraction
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
from llm.llm_setup import run_llm_only, reconcile_ocr_with_llm, summarise_text
from config import QWEN

# Make the app title
st.title("Vision2Summary (Reconciled)")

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

    # Get the llm extracted text
    with st.spinner("Reading Image with LLM..."):
        llm_text = run_llm_only(QWEN, tmp_path)

    # Show the llm text
    st.subheader("Extracted LLM Text (QWEN)")
    st.write(llm_text)

    # Get the reconciled text
    with st.spinner("Reconciling OCR and LLM Text..."):
        reconciled_text = reconcile_ocr_with_llm(QWEN, tmp_path, raw_text, llm_text)

    # Show the reconciled text
    st.subheader("Reconciled OCR (PaddleOCR) and LLM Text (QWEN)")
    st.write(reconciled_text)

    # Generate executive summary
    with st.spinner("Generating Executive Summary..."):
        summary = summarise_text(QWEN, reconciled_text)

    # Writes the executive summary
    st.subheader("Executive Summary")
    st.write(summary)

    # Delete the temporary image
    os.remove(tmp_path)
