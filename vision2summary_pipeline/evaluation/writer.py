"""
Contains functions to write the results to .csv files.
"""

import csv
from pathlib import Path


# Columns of the benchmark results.csv and summary.csv
NUMERIC_RESULT_FIELDS = ["confidence", "wer", "cer", "precision", "recall", "f1", "time_sec"]
RESULT_FIELDS = ["dataset", "image", "method", "confidence", "wer", "cer",
                 "precision", "recall", "f1", "time_sec", "text"]
SUMMARY_FIELDS = ["dataset", "method", "images", "confidence", "wer", "median_wer", "cer", "median_cer",
                  "precision", "recall", "f1", "median_f1", "avg_time_sec"]


def write_ocr_results(path, base_name, model_name, results):
    """
    Writes the text, confidence and bounding box output results of an OCR model into a csv file

    Parameters:
        path: image results output path
        base_name: base name of the image
        model_name: name of the OCR model
        results: output results of the OCR model

    Returns:
        None
    """

    # Create the filename of the results
    filename = f'{base_name}_{model_name}_results.csv'

    # Add file to path
    filepath = Path(path) / filename

    # Open a new file as the filename
    with open(filepath, mode = 'w', newline = '', encoding = 'utf-8') as file:
        writer = csv.writer(file)

        # Write the text, confidence and bounding box output results into file
        writer.writerow(["text", "confidence", "bbox"])

        for text, conf, bbox in results:
            writer.writerow([text, round(conf, 4), bbox])


def write_image_results(path, base_name, model_confidences):
    """
    Writes the average confidence of each model for one image into a csv file

    Parameters:
        path: image result output path (model comparison path)
        base_name: base name of the image
        model_confidences: {model_name: average confidence}

    Returns:
        None
    """

    # Create the filename for the model comparisons
    filename = f'{base_name}_model_comparison.csv'

    # Add file to path
    filepath = Path(path) / filename

    # Open a new file as the filename
    with open(filepath, mode = "w", newline = "", encoding = "utf-8") as file:
        writer = csv.writer(file)

        # Write the average confidence results into file
        writer.writerow(["model", "avg_confidence"])

        for model_name, conf in model_confidences.items():
            writer.writerow([model_name, round(conf, 4)])


def write_csv(filepath, rows, fields):
    """
    Writes a list of rows into a csv file with the given columns

    Parameters:
        filepath: path of the csv file
        rows: list of rows, each a dict of {column name: value}
        fields: list of column names, in order

    Returns:
        None
    """

    # Make the folder if it does not exist yet
    filepath = Path(filepath)
    filepath.parent.mkdir(parents = True, exist_ok = True)

    # Open a new file
    with open(filepath, mode = "w", newline = "", encoding = "utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames = fields, extrasaction = "ignore")

        # Write the column names, then every row into file
        writer.writeheader()
        writer.writerows(rows)


def build_result_rows(dataset, image_name, method_results):
    """
    Turns the results of every method for one image into rows for results.csv

    Parameters:
        dataset: name of the dataset
        image_name: name of the image
        method_results: the results of all the methods

    Returns:
        rows: one row for each method
    """

    rows = []

    # Loop through each method's results
    for method, result in method_results.items():

        # Make a row with the dataset, image, method, scores and text
        row = {"dataset": dataset, "image": image_name, "method": method}
        for field in NUMERIC_RESULT_FIELDS:
            row[field] = result[field]
        row["text"] = result["text"]

        rows.append(row)

    # Return the rows
    return rows


def read_results(dataset_dir):
    """
    Reads the rows of an existing results.csv back in (used to carry on a stopped run)

    Parameters:
        dataset_dir: output folder of the dataset

    Returns:
        rows: rows of results.csv
    """

    # Get the path of results.csv and return nothing if it does not exist yet
    filepath = Path(dataset_dir) / "metrics" / "results.csv"
    if not filepath.exists():
        return []

    rows = []

    # Open the file and read each row
    with open(filepath, newline = "", encoding = "utf-8-sig") as file:
        for row in csv.DictReader(file):

            # Turn the numbers back into floats (blank values become None)
            for field in NUMERIC_RESULT_FIELDS:
                if row.get(field):
                    row[field] = float(row[field])
                else:
                    row[field] = None

            rows.append(row)

    # Return the rows
    return rows


def write_results(dataset_dir, dataset, rows, method_summaries):
    """
    Writes every image/method row to results.csv, and the averages of each method to summary.csv

    Parameters:
        dataset_dir: output folder of the dataset
        dataset: name of the dataset
        rows: every image/method row so far
        method_summaries: {method_name: averages} from summarise_methods

    Returns:
        None
    """

    # Write every image/method row into results.csv
    write_csv(Path(dataset_dir) / "metrics" / "results.csv", rows, RESULT_FIELDS)

    # Add the dataset and method name to each method's averages
    summary_rows = []
    for method, summary in method_summaries.items():
        summary_row = dict(summary)
        summary_row["dataset"] = dataset
        summary_row["method"] = method
        summary_rows.append(summary_row)

    # Write the averages of each method into summary.csv
    write_csv(Path(dataset_dir) / "metrics" / "summary.csv", summary_rows, SUMMARY_FIELDS)