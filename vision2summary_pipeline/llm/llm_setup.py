"""
Define LLM functions 
"""


from config import MAX_LLM_IMAGE_SIDE, RETRY_LLM_IMAGE_SIDE
import cv2
import ollama
from llm.llm_prompts import SUMMARISE_PROMPT, LLM_ONLY_PROMPT, OCR_IMPROVE_PROMPT, OCR_RECONCILE_PROMPT


def encode_image(img_path, max_side=MAX_LLM_IMAGE_SIDE):
    """
    Shrinks an image and converts it into PNG bytes if it is too large

    Parameters:
        img_path: the image path
        max_side: largest image size

    Returns:
        png_bytes = the image as PNG bytes
    """

    # Gets the image
    img = cv2.imread(str(img_path))

    # Get the size of the image
    height, width = img.shape[:2]

    longest_side = max(height, width)
    # Check if longest side is larger than the maximum size
    if longest_side > max_side:
        # Shrink the image to fit within the maximum size by scale
        scale = max_side / longest_side
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Convert the image into PNG bytes
    success, png_bytes = cv2.imencode(".png", img)
    png_bytes = png_bytes.tobytes()

    # Return the PNG bytes
    return png_bytes


def unload_model(model_name):
    """
    Unloads the LLM from Ollama, so it is loaded again fresh on the next request

    Parameters:
        model_name: the LLM model

    Returns:
        None
    """

    # An empty prompt with keep_alive = 0 tells Ollama to unload the model
    ollama.generate(model=model_name, prompt="", keep_alive=0)


def query_ollama(model_name, prompt, img_path=None):
    """
    Sends prompt and required files to LLMs using ollama

    Parameters:
        model_name: the LLM model
        prompt: the prompt to send
        img_path: the image path 

    Returns:
        llm_response: LLM's response
    """

    # LLM configurations in ollama
    options = {
        # Size of context window
        "num_ctx": 16000,
        # The LLM creativeness
        "temperature": 0,
        # Sets the random number seed
        "seed": 30,
        # Maximum number of tokens
        "num_predict": 4000
    }

    # Query Ollama with no image
    if img_path is None:
        # Generate the response 
        response = ollama.generate(model=model_name, prompt=prompt, options=options)
    else:
        # Query Ollama with image
        try:
            image = encode_image(img_path, MAX_LLM_IMAGE_SIDE)
            response = ollama.generate(model=model_name, prompt=prompt, images=[image], options=options)
        # If error running with image, try smaller image size
        except ollama.ResponseError:
            # Reload it first
            unload_model(model_name)
            image = encode_image(img_path, RETRY_LLM_IMAGE_SIDE)
            try:
                response = ollama.generate(model=model_name, prompt=prompt, images=[image], options=options)
            # If it fails again, reload the model so the next image is not affected, then skip this image
            except ollama.ResponseError:
                unload_model(model_name)
                raise

    # Remove blank spaces from both ends of response
    llm_response = response["response"].strip()

    # Return the LLM's response
    return llm_response


def summarise_text(model_name, text):
    """
    Summarises a text using an LLM model

    Parameters:
        model_name: the LLM model
        text: the extracted text

    Returns:
        summarised_text: the summarised text
    """

    # Get prompt for summarisation
    prompt = SUMMARISE_PROMPT.format(text=text)

    # Get summarised text
    summarised_text = query_ollama(model_name, prompt)

    # Return summarised text
    return summarised_text


def run_llm_only(model_name, img_path):
    """
    Performs OCR using LLMs

    Parameters:
        model_name: the LLM model
        img_path: the image path

    Returns:
        extracted_text: the extracted text using LLMs
    """

    # Get extracted text
    extracted_text = query_ollama(model_name, LLM_ONLY_PROMPT, img_path)

    # Return extracted text
    return extracted_text


def improve_ocr_with_llm(model_name, img_path, ocr_text):
    """
    Using LLMs to improve upon text extracted from OCR engines

    Parameters:
        model_name: the LLM model
        img_path: the image path
        ocr_text: extracted text from OCRs

    Returns:
        improved_text: the improved extracted text
    """

    # Get prompt for improving extracted text from OCRs
    prompt = OCR_IMPROVE_PROMPT.format(ocr_text=ocr_text)

    # Get improved text
    improved_text = query_ollama(model_name, prompt, img_path)

    # Return improved text
    return improved_text


def reconcile_ocr_with_llm(model_name, img_path, ocr_text, llm_text):
    """
    Reconciles two OCR methods to find best extracted text

    Parameters:
        model_name: the LLM model
        img_path: the image path
        ocr_text: extracted text from OCRs
        llm_text: extracted text from LLMs

    Returns:
        reconciled_text: improved text reconciled from both OCR methods
    """

    # Get prompt for reconciling 
    prompt = OCR_RECONCILE_PROMPT.format(ocr_text=ocr_text, llm_text=llm_text)

    # Get reconciled text
    reconciled_text = query_ollama(model_name, prompt, img_path)

    return reconciled_text
