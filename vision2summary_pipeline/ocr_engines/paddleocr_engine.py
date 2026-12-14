"""
Performs OCR using PaddleOCR engine and returns text, confidence, and bounding box for each line of text.
"""

from data.preprocessing import preprocess_image
from data.utility import sort_boxes_reading_order


def run_paddleocr(paddleocr_reader, img):
    """
    Extracts text from image using PaddleOCR model

    Parameters:
        paddleocr_reader: the paddleocr_reader reader
        img: image path

    Returns:
        paddle_results: list of (text, confidence, box) for each line of text
    """

    # Use PaddleOCR model to extract text
    paddle_data = paddleocr_reader.ocr(img)

    paddle_results = []
    # Loop through each page
    for page in paddle_data:

        # Check if there is a page
        if not page:
            continue

        # Loop through each text item in page and get each line results
        for item in page:
            bbox, (text, conf) = item
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            box = [min(xs), min(ys), max(xs), max(ys)]
            paddle_results.append((text.strip(), conf, box))

    # Return OCR results
    return paddle_results


def run_paddleocr_pipeline(paddleocr_reader, img_path):
    """
    Runs the paddleocr pipeline where it:
    - preprocesses the image
    - performs ocr with paddleocr
    - sorts the lines by reading order
    - returns results as {"full_text": the complete extracted text, "lines": list of (text, conf, box) for each line}

    Parameters:
        paddleocr_reader: the paddleocr reader
        img: image path or numpy array
    
    Returns:
        results: {"full_text": the complete extracted text, "lines": list of (text, conf, box) for each line}
    """

    # Preprocess the img
    processed_img = preprocess_image(img_path)
    # Get the results of OCR
    lines = sort_boxes_reading_order(run_paddleocr(paddleocr_reader, processed_img))
    # Get the full extracted text
    full_text = "\n".join([text for text, conf, box in lines])

    # Combines results and full text
    results = {"full_text": full_text, "lines": lines}

    # Return results
    return results