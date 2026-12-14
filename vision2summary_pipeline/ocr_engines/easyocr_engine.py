"""
Performs OCR using EasyOCR engine and returns text, confidence, and bounding box for each line of text.
"""

from data.preprocessing import preprocess_image
from data.utility import sort_boxes_reading_order


def run_easyocr(easyocr_reader, img):
    """
    Extracts text from image using EasyOCR model

    Parameters:
        easyocr_reader: the easyocr reader
        img: image path or numpy array

    Returns:
        easy_results: list of (text, confidence, box) for each line of text
    """
        
    # Use EasyOCR model to extract text
    easy_data = easyocr_reader.readtext(img)

    easy_results = []

    # Loop through each line of text in easy data
    for (bbox, text, conf) in easy_data:

        # Get a box from the four corner points
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        box = [min(xs), min(ys), max(xs), max(ys)]

        # Add (text, confidence, bbox) to results
        easy_results.append((text.strip(), conf, box))

    # Return OCR results
    return easy_results


def run_easyocr_pipeline(easyocr_reader, img_path):
    """
    Runs the easyocr pipeline where it:
    - preprocesses the image
    - performs ocr with easyocr
    - sorts the lines by reading order
    - returns results as {"full_text": the complete extracted text, "lines": list of (text, conf, box) for each line}

    Parameters:
        easyocr_reader: the easyocr reader
        img: image path or numpy array
    
    Returns:
        results: {"full_text": the complete extracted text, "lines": list of (text, conf, box) for each line}
    """

    # Preprocess the img
    processed_img = preprocess_image(img_path)
    # Get the results of OCR
    lines = sort_boxes_reading_order(run_easyocr(easyocr_reader, processed_img))
    # Get the full extracted text
    full_text = "\n".join([text for text, conf, box in lines])

    # Combines results and full text
    results = {"full_text": full_text, "lines": lines}

    # Return results
    return results
