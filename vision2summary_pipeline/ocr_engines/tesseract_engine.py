"""
Performs OCR using Tesseract engine and returns text, confidence, and bounding box for each line of text.
"""


import pytesseract

from data.preprocessing import preprocess_image
from data.utility import sort_boxes_reading_order


def run_tesseract(img):
    """
    Extracts text from image using Tesseract model

    Parameters:
        img: image path or numpy array

    Returns:
        tess_results: list of (text, confidence, box) for each line of text
    """

    # Use Tesseract model to extract text
    tess_data = pytesseract.image_to_data(img, lang='eng', output_type=pytesseract.Output.DICT, config='--oem 3')

    lines = {}

    # Loop through each line in tess data
    for i in range(len(tess_data['text'])):

        # Get text, confidence and line number for tess data
        text = tess_data['text'][i].strip()

        if not text:
            continue

        # Get confidence
        conf = float(tess_data['conf'][i])

        # Get the page, block, paragraph, and line numbers
        line_num = (tess_data['page_num'][i], tess_data['block_num'][i], tess_data['par_num'][i], tess_data['line_num'][i])

        left = tess_data['left'][i]
        top = tess_data['top'][i]
        width = tess_data['width'][i]
        height = tess_data['height'][i]

        # Correspond each line of text and confidence to each line number
        if line_num not in lines:
            lines[line_num] = []
        lines[line_num].append((text, conf / 100, left, top, left + width, top + height))

    tess_results = []

    # Loop through each line of text in tess data
    for line_num in sorted(lines):

        # All (word, confidence) pairs for each line of text
        words = lines[line_num]

        # Join all words into one line of text
        line_text = " ".join([w[0] for w in words]).strip()
        # Average the confidence for one line of text
        line_conf = sum(w[1] for w in words) / len(words)

        x_mins = [w[2] for w in words]
        y_mins = [w[3] for w in words]
        x_maxs = [w[4] for w in words]
        y_maxs = [w[5] for w in words]
        box = [min(x_mins), min(y_mins), max(x_maxs), max(y_maxs)]

        # Checks line of text not blank
        if line_text:
            # Add (text, confidence, box) to results
            tess_results.append((line_text, line_conf, box))

    # Return OCR results
    return tess_results


def run_tesseract_pipeline(img_path):
    """
    Runs the tesseract pipeline where it:
    - preprocesses the image
    - performs ocr with tesseract
    - sorts the lines by reading order
    - returns results as {"full_text": the complete extracted text, "lines": list of (text, conf, box) for each line}

    Parameters:
        img: image path or numpy array
    
    Returns:
        results: {"full_text": the complete extracted text, "lines": list of (text, conf, box) for each line}
    """

    # Preprocess the img
    processed_img = preprocess_image(img_path)
    # Get the results of OCR
    lines = sort_boxes_reading_order(run_tesseract(processed_img))
    # Get the full extracted text
    full_text = "\n".join([text for text, conf, box in lines])

    # Combines results and full text
    results = {"full_text": full_text, "lines": lines}

    # Return results
    return results