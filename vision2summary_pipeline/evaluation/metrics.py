"""
Calculate metrics from OCR results.
"""

import statistics
from collections import Counter
from jiwer import wer, cer
from data.normalise_gt import normalise_for_metric


def calculate_img_confidence(ocr_results):
    """
    Calculate the overall image confidence score from OCR results

    Parameters:
        ocr_results: ocr_results in form of (text, confidence, bounding box) for each line of text

    Returns:
        total_conf: overall image confidence score
    """

    # Check if ocr_results is empty and return 0.0 if so
    if not ocr_results:
        return 0.0
    
    # Calculate the overall confidence score by averaging the confidence scores
    total_conf_sum = sum(conf for _, conf, _ in ocr_results)
    total_conf = total_conf_sum / len(ocr_results)

    # Return the overall confidence score
    return total_conf


def calculate_img_wer_cer(gt_text, pred_text, dataset_name):
    """
    Calculate the wer and cer score of an image from OCR results

    Parameters:
        gt_text: the ground truth text
        pred_text: the predicted text
        dataset_name: the dataset name

    Returns:
        wer_score: image wer score
        cer_score: image cer score
    """

    # Get normalised predicted and ground truth text
    pred_text = normalise_for_metric(pred_text, dataset_name)
    gt_text = normalise_for_metric(gt_text, dataset_name)

    # Checks if there is ground truth
    if not gt_text:
        return None, None

    # Get wer and cer scores of image
    wer_score = wer(gt_text, pred_text)
    cer_score = cer(gt_text, pred_text)

    # Return wer and cer scores
    return wer_score, cer_score


def calculate_img_prf(gt_text, pred_text, dataset_name):
    """
    Calculate word precision, recall and F1 of an image from OCR results

    Parameters:
        gt_text: the ground truth text
        pred_text: the predicted text
        dataset_name: the dataset name

    Returns:
        precision: share of the predicted words that are in the ground truth
        recall: share of the ground truth words that were predicted
        f1: combines precision and recall
        (all None if the ground truth is empty)
    """

    # Get normalised predicted and ground truth text and seperates into words
    gt_words = normalise_for_metric(gt_text, dataset_name).split()
    pred_words = normalise_for_metric(pred_text, dataset_name).split()

    # Checks if there is ground truth
    if not gt_words:
        return None, None, None

    # Gets the count of each word
    gt_counts = Counter(gt_words)
    pred_counts = Counter(pred_words)

    # Get the count of how many words match
    matched = 0
    for word in pred_counts:
        matched += min(pred_counts[word], gt_counts[word])

    # Calculate precision
    if pred_words:
        precision = matched / len(pred_words)
    else:
        precision = 0.0

    # Calculate recall
    recall = matched / len(gt_words)

    # Calculate f1
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    # Return precision, recall, and f1 metrics
    return precision, recall, f1


def summarise_methods(all_rows):
    """
    All metrics of a method are combined into 1 dictionary

    Parameters:
        all_rows: all the row results

    Returns:
        method_summaries: all the method summaries in a dictionary
    """

    methods = {}
    # Loops through all the rows
    for row in all_rows:
        # Groups rows by method
        if row["method"] not in methods:
            methods[row["method"]] = []
        methods[row["method"]].append(row)

    method_summaries = {}

    # Go through each method
    for method, rows in methods.items():
        # Get number of images
        summary = {"images": len(rows)}

        # Loop through each metric
        for field in ["confidence", "wer", "cer", "precision", "recall", "f1", "time_sec"]:
            # Gets the metric values
            values = [row[field] for row in rows if row[field] is not None]
            if not values:
                continue

            # Gets the average metric values
            if field == "time_sec":
                summary["avg_time_sec"] = sum(values) / len(values)
            else:
                summary[field] = sum(values) / len(values)

            # Gets the median values for wer, cer, and f1
            if field in ["wer", "cer", "f1"]:
                summary["median_" + field] = statistics.median(values)

        # Adds the summary to the dictionary
        method_summaries[method] = summary

    # Return the method summaries
    return method_summaries