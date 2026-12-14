"""
Compares the OCR models (Tesseract, EasyOCR, PaddleOCR) and LLM models (Qwen, Gemma) on the test datasets
The test datasets have no ground truth.
"""


import logging
from ocr_engines.reader_setup import easyocr_reader, paddleocr_reader
from config import TEST_PATH, TEST_OUTPUT_PATH, QWEN, GEMMA
from data.loader import get_all_dataset_paths, find_images
from evaluation.metrics import calculate_img_confidence
from evaluation.writer import write_ocr_results, write_image_results
from ocr_engines.tesseract_engine import run_tesseract_pipeline
from ocr_engines.easyocr_engine import run_easyocr_pipeline
from ocr_engines.paddleocr_engine import run_paddleocr_pipeline
from llm.llm_setup import run_llm_only


def main():
    """
    Extracts text from the test images using every OCR model and LLM, and
    writes the results and confidences into dedicated directories

    Parameters:
        None

    Returns:
        None
    """

    # Disable warning messages to display clean output
    logging.disable(logging.WARNING)

    # Loop through each test dataset
    for dataset_path in get_all_dataset_paths(TEST_PATH):

        # Get the output path of the dataset
        dataset_output_path = TEST_OUTPUT_PATH / dataset_path.name

        # Loop through each image in images folder
        for img_path in find_images(dataset_path):

            # Get the name of the file
            base_name = img_path.stem

            # Make a folder for the image's results inside the dataset folder
            image_results_path = dataset_output_path / base_name
            image_results_path.mkdir(parents = True, exist_ok = True)

            # Get the OCR results from each model 
            ocr_results = {
                "tesseract": run_tesseract_pipeline(img_path)["lines"],
                "easyocr": run_easyocr_pipeline(easyocr_reader, img_path)["lines"],
                "paddleocr": run_paddleocr_pipeline(paddleocr_reader, img_path)["lines"],
            }

            # Writes the text, confidence and bounding box of each model into a file
            image_confidences = {}
            for model_name, results in ocr_results.items():
                write_ocr_results(image_results_path, base_name, model_name, results)
                image_confidences[model_name] = calculate_img_confidence(results)

            # Generate llm only text extraction
            for model in [QWEN, GEMMA]:
                text = run_llm_only(model, img_path)

                # Get the filepath of the LLM text
                model_name = model.replace(":", "_")
                # Create the filepath for each llm
                filepath = image_results_path / f"{base_name}_{model_name}_results.txt"

                # Write the LLM text into a file
                with open(filepath, mode = "w", encoding = "utf-8") as file:
                    file.write(text)

            # Write the OCR model comparison of confidence into a file
            write_image_results(image_results_path, base_name, image_confidences)


if __name__ == '__main__':
    main()