"""
Main program running the 4 methods on the benchmark datasets.
"""


import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from paddleocr import PaddleOCR
from config import QWEN, BENCHMARKS_OUTPUT_PATH, ICDAR_DATASET_PATH, FUNSD_DATASET_PATH, RDCL_DATASET_PATH
from data.loader import find_images, get_ground_truth_directories
from data.normalise_gt import parse_sroie_gt, parse_funsd_gt, parse_rdcl_gt
from evaluation.metrics import calculate_img_confidence, calculate_img_wer_cer, calculate_img_prf, summarise_methods
from evaluation.writer import build_result_rows, read_results, write_results
from ocr_engines.paddleocr_engine import run_paddleocr_pipeline
from llm.llm_setup import query_ollama, run_llm_only, improve_ocr_with_llm, reconcile_ocr_with_llm

# Hide PaddlePaddle's start-up warnings 
os.environ["GLOG_minloglevel"] = "2"

# Set project folder
sys.path.insert(0, str(Path(__file__).parent))

# Datasets to run
DATASET_NAMES = ["sroie", "funsd", "rdcl"]

# False: delete the old outputs and start again
# True:  keep the old outputs and skip images already done
RESUME = False

# Each dataset's images, ground truth parser and ground truth file ending
DATASETS = {
    "sroie": {"path": ICDAR_DATASET_PATH, "gt_parser": parse_sroie_gt, "gt_suffix": ".csv"},
    "funsd": {"path": FUNSD_DATASET_PATH, "gt_parser": parse_funsd_gt, "gt_suffix": ".json"},
    "rdcl": {"path": RDCL_DATASET_PATH, "gt_parser": parse_rdcl_gt, "gt_suffix": "-pc-gt.xml"},
}


def run_all_methods(paddle_reader, img_path):
    """
    Runs the 4 methods on one image

    Parameters:
        paddle_reader: the paddleocr reader
        img_path: the image path

    Returns:
        results: {method_name: {"text", "confidence", "time_sec"}}
    """
    results = {}

    # Perform PaddleOCR and save results
    start = time.perf_counter()
    ocr_result = run_paddleocr_pipeline(paddle_reader, img_path)
    ocr_time = time.perf_counter() - start
    ocr_text = ocr_result["full_text"]
    results["paddleocr"] = {"text": ocr_text, "confidence": calculate_img_confidence(ocr_result["lines"]),
                            "time_sec": ocr_time}

    # Perform Qwen LLM and save results
    start = time.perf_counter()
    llm_text = run_llm_only(QWEN, img_path)
    results["llm_only"] = {"text": llm_text, "confidence": None, "time_sec": time.perf_counter() - start}

    # Perform PaddleOCR + Qwen LLM and save results
    start = time.perf_counter()
    text = improve_ocr_with_llm(QWEN, img_path, ocr_text)
    results["paddleocr+llm"] = {"text": text, "confidence": None, "time_sec": time.perf_counter() - start}

    # Perform PaddleOCR and Qwen reconcile and save results
    start = time.perf_counter()
    text = reconcile_ocr_with_llm(QWEN, img_path, ocr_text, llm_text)
    results["paddleocr+llm_reconciled"] = {"text": text, "confidence": None, "time_sec": time.perf_counter() - start}

    # Returns the results
    return results


def run_dataset(dataset_name, paddle_reader):
    """
    Runs every image in one dataset through the 4 methods

    Parameters:
        dataset_name: the name of the dataset
        paddle_reader: paddleocr reader

    Returns:
        None
    """
    dataset = DATASETS[dataset_name]

    # Gets output and ground truth paths
    output_dir = BENCHMARKS_OUTPUT_PATH / dataset["path"].name
    gt_dir = get_ground_truth_directories(dataset["path"])

    # Check if resuming and Load already saved rows
    if RESUME:
        all_rows = read_results(output_dir)
    else:
        # If not delete the old output folder
        if output_dir.exists():
            shutil.rmtree(output_dir)
        all_rows = []

    # Collects the filenames already finished into a set
    done_images = set([row["image"] for row in all_rows])

    # Loop through images
    for img_path in find_images(dataset["path"]):
        # Get the gt_path
        gt_path = gt_dir / (img_path.stem + dataset["gt_suffix"])

        # Skips images already finished or have no ground truth
        if img_path.name in done_images or not gt_path.exists():
            continue

        try:
            # Get ground truth
            gt_text = dataset["gt_parser"](gt_path)

            # Skip images with no ground truth text
            if not gt_text:
                continue

            # Runs all the methods on the image
            results = run_all_methods(paddle_reader, img_path)

            # Score every method against the ground truth
            for result in results.values():
                result["wer"], result["cer"] = calculate_img_wer_cer(gt_text, result["text"], dataset_name)
                # precision, recall, and F1 
                result["precision"], result["recall"], result["f1"] = calculate_img_prf(
                    gt_text, result["text"], dataset_name)
        except Exception:
            # Skip the image and continue
            print(f"Failed: {img_path.name}")
            traceback.print_exc()
            continue

        # Writes the results
        all_rows += build_result_rows(dataset_name, img_path.name, results)
        write_results(output_dir, dataset_name, all_rows, summarise_methods(all_rows))


def main():
    """
    Runs all benchmark datasets through the pipeline and saves the results.

    Parameters:
        None

    Returns:
        None
    """

    # Load Qwen before the first image
    query_ollama(QWEN, "Reply with OK.")

    # Get the paddleocr reader
    paddle_reader = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

    # loop through each dataset in dataset names
    for dataset_name in DATASET_NAMES:
        run_dataset(dataset_name, paddle_reader)


if __name__ == '__main__':
    main()