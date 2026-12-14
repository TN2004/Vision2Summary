"""
Normalises all ground truth into a single format.
"""

import re
import json
import xml.etree.ElementTree as ET
from data.utility import polygon_to_box, sort_boxes_reading_order


def normalise_text(text):
    """
    Cleans up the spacing of a text so the ground truth and OCR text match

    Parameters:
        text: text to normalise

    Returns:
        text: normalised text
    """

    # Remove the invisible byte order mark 
    text = text.replace("﻿", "")

    # Strips the spaces at the front and end of text
    text = " ".join(text.split())

    # Remove the spaces, tabs, and new lines before punctuation and closing brackets
    for char in ".,!?;:)]}":
        text = text.replace(" " + char, char)

    # Removes the space after opening brackets
    for char in "([{":
        text = text.replace(char + " ", char)

    # Return the normalised text
    return text


def normalise_rdcl_text(text):
    """
    Joins any hyphenated words then parse to normalise text

    Parameters:
        text: text to normalise

    Returns:
        text: normalised text
    """

    # Return empty text if region has no text
    if text is None:
        return ""

    # Remove a the hypen "-" between two words
    text = re.sub(r"(?<=[A-Za-z])-[ \t]*\r?\n[ \t]*(?=[A-Za-z])", "", text)

    # Get the normalised text
    text = normalise_text(text)

    # Return the normalised text
    return text


def join_rdcl_regions(region_texts):
    """
    Joins the RDCL region if the text is split over two regions

    Parameters:
        region_texts: the text regions

    Returns:
        text: normalised text
    """

    parts = []

    # For each text line in a region
    for text in region_texts:
        # Checks whether the previous text line and this text line ends in "-"
        if parts and parts[-1].endswith("-") and text[0].islower():
            # Add the text lines together
            parts[-1] = parts[-1][:-1] + text
        # Add the part to the list
        else:
            parts.append(text)

    # Get normalised text
    text = normalise_rdcl_text(" ".join(parts))

    # Return text
    return text


def normalise_for_metric(text, dataset_name):
    """
    Chooses which function the text is normalised to depending on dataset

    Parameters:
        text: text to normalise
        dataset_name: the name of the dataset

    Returns:
        text: normalised text
    """

    # Checks if dataset is rdcl and send normalise rdcl function
    if dataset_name == "rdcl":
        function = normalise_rdcl_text(text).lower()
    # Otherwise send to normal normalise function
    else:
        function = normalise_text(text).lower()

    # Return chosen function
    return function


def parse_sroie_gt(gt_path):
    """
    Sroie has text line format of "x1, y1, x2, y2, x3, y3, x4, y4, text".
    Converts it into normalised text for reading order.

    Parameters:
        gt_path: the path of the ground truth

    Returns:
        normalised_text: normalised sroie ground truth text
    """

    lines = []

    # Opens the file
    with open(gt_path, encoding="utf-8-sig") as f:
        # Loops through each line
        for line in f:
            # Splits the line by parts for first 8 commas
            parts = line.strip().split(",", 8)
            # Skips rows which do not have 8 coordinates
            if len(parts) < 9:
                continue

            # Gets the coordinates by converting the 8 piece strings into integers
            coords = [int(x) for x in parts[:8]]
            # Normalises the text
            text = normalise_text(parts[8])
            # If there is text, add the normalised text with the normalised coordinates
            if text:
                lines.append((text, polygon_to_box(coords)))

    # Sort the lines by reading order
    lines = sort_boxes_reading_order(lines)
    # Joins the sorted text and normalise
    normalised_text = normalise_text(" ".join([text for text, box in lines]))

    # Return normalised text
    return normalised_text


def parse_funsd_gt(gt_path):
    """
    Funsd is a .json file with has text entry and box entry [x_min, y_min, x_max, y_max].
    Converts it into normalised text for reading order.

    Parameters:
        gt_path: the path of the ground truth

    Returns:
        normalised_text
    """

    # Opens the file
    with open(gt_path, encoding="utf-8") as f:
        # Converts the json file into a dictionary
        data = json.load(f)

    lines = []

    # Loops through each entry in the structure
    for entry in data["form"]:
        # Normalises the text from "text"
        for word in entry["words"]:
            text = normalise_text(word["text"])
            # If there is text, add the normalised text with the coordinates
            if text:
                lines.append((text, word["box"]))

    # Sort the lines by reading order
    lines = sort_boxes_reading_order(lines)
    # Joins the sorted text and normalise
    normalised_text = normalise_text(" ".join([text for text, box in lines]))

    # Return normalised text
    return normalised_text


def parse_rdcl_gt(gt_path):
    """
    Rdcl is an xml file.
    Converts it into normalised text for reading order.

    Parameters:
        gt_path: the path of the ground truth

    Returns:
        normalised_text
    """

    # Loads the xml file and get the top element
    root = ET.parse(gt_path).getroot()

    regions = {}

    # Loops through the regions and finds the text region
    for region in root.iterfind(".//{*}TextRegion"):
        # Normalises the rdcl text
        text = normalise_rdcl_text(region.findtext("{*}TextEquiv/{*}Unicode"))
        # Checks if there is text and if so stores it under id
        if text:
            regions[region.get("id")] = text

    region_texts = []

    # Loops through the regions and finds the reading order entry
    for region_ref in root.iterfind(".//{*}RegionRefIndexed"):
        # Gets the id it points to
        region_id = region_ref.get("regionRef")
        # If id is in region append text to text regions
        if region_id in regions:
            region_texts.append(regions[region_id])

    # Join the text regions
    normalised_text = join_rdcl_regions(region_texts)

    # Return normalised text
    return normalised_text