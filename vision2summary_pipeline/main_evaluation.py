"""
Main program running the 4 methods on the evaluation datasets.
"""


import shutil
import traceback
from main_benchmark import run_all_methods
from paddleocr import PaddleOCR
from config import QWEN, EVALUATION_PATH, EVALUATION_OUTPUT_PATH
from data.loader import get_all_dataset_paths, find_images
from evaluation.writer import read_results, write_csv
from llm.llm_setup import query_ollama


# False: delete the old outputs and start again
# True:  keep the old outputs and skip images already done
RESUME = False

# Columns of results.csv and summary.csv
RESULT_FIELDS = ["dataset", "image", "method", "confidence", "time_sec", "text"]
SUMMARY_FIELDS = ["dataset", "method", "images", "confidence", "avg_time_sec"]


def summarise_confidence(dataset_name, rows):
    """
    Mean confidence and average time of each method are combined into rows

    Parameters:
        dataset_name: the name of the dataset
        rows: all the result rows so far

    Returns:
        summary_rows: one summary row for each method
    """

    methods = {}
    # Loops through all the rows
    for row in rows:
        # Groups rows by method
        if row["method"] not in methods:
            methods[row["method"]] = []
        methods[row["method"]].append(row)

    summary_rows = []

    # Go through each method
    for method, method_rows in methods.items():
        # Get number of images
        summary = {"dataset": dataset_name, "method": method, "images": len(method_rows)}

        # Gets the mean confidence 
        confidences = [row["confidence"] for row in method_rows if row["confidence"] is not None]
        if confidences:
            summary["confidence"] = sum(confidences) / len(confidences)

        # Gets the average time
        times = [row["time_sec"] for row in method_rows]
        summary["avg_time_sec"] = sum(times) / len(times)

        # Adds the summary to the list
        summary_rows.append(summary)

    # Return the summary rows
    return summary_rows


def run_dataset(dataset_path, paddle_reader):
    """
    Runs every image in one evaluation dataset through the 4 methods

    Parameters:
        dataset_path: the path of the dataset
        paddle_reader: paddleocr reader

    Returns:
        None
    """

    # Gets output path
    output_dir = EVALUATION_OUTPUT_PATH / dataset_path.name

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
    for img_path in find_images(dataset_path):
        # Skips images already finished
        if img_path.name in done_images:
            continue

        try:
            # Runs all the methods on the image
            results = run_all_methods(paddle_reader, img_path)
        except Exception:
            # Skip the image and continue
            print(f"FAILED {img_path.name}")
            traceback.print_exc()
            continue

        # Adds a row for each method
        for method, result in results.items():
            all_rows.append({"dataset": dataset_path.name, "image": img_path.name, "method": method,
                             "confidence": result["confidence"], "time_sec": result["time_sec"],
                             "text": result["text"]})

        # Writes the results
        write_csv(output_dir / "metrics" / "results.csv", all_rows, RESULT_FIELDS)
        write_csv(output_dir / "metrics" / "summary.csv", summarise_confidence(dataset_path.name, all_rows),
                  SUMMARY_FIELDS)


def main():
    """
    Runs all evaluation datasets through the pipeline and saves the results.

    Parameters:
        None

    Returns:
        None
    """

    # Load Qwen before the first image
    query_ollama(QWEN, "Reply with OK.")

    # Get the paddleocr reader
    paddle_reader = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

    # loop through each dataset in the evaluation datasets
    for dataset_path in get_all_dataset_paths(EVALUATION_PATH):
        run_dataset(dataset_path, paddle_reader)


if __name__ == '__main__':
    main()