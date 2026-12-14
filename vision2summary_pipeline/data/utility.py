"""
Utility functions.
"""

import statistics


def polygon_to_box(coords):
    """
    Converts polygon coordinates into box min and max coordinates 

    Parameters:
        coords: list containing coordinates of polygon

    Returns:
        box_values: list containing border values of a box
    """

    # Get the x and y values of the coords
    xs = coords[0::2]
    ys = coords[1::2]

    # Get min and max of x and y values
    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)

    box_values = [x_min, y_min, x_max, y_max]

    # Return box values 
    return box_values


def box_centre_y(box):
    """
    Get the centre value of the y-axis

    Parameters:
        box: array containing border values of a box

    Returns:
        centre_y: value of the centre y value
    """

    # Calculate the centre y value
    centre_y = (box[1] + box[3]) / 2

    # Return the centre y value
    return centre_y


def box_height(box):
    """
    Get the height of the box

    Parameters:
        box: array containing border values of a box

    Returns:
        box_height: the height of the box
    """

    # Calculate the box height
    box_height = max(1.0, box[3] - box[1])

    # Return the box height
    return box_height


def get_box(text_line):
    """
    Gets the bounding box of a text line

    Parameters:
        text_line: a text line with either (text, bbox) in ground truth or (text, confidence, bbox) for OCR

    Returns:
        box: the bounding box of a text line
    """

    # Gets the bounding box of a text line
    box = text_line[-1]

    # Returns the bounding box
    return box


def sort_boxes_reading_order(text_lines):
    """
    Sorts the bounding boxes by human reading order (top to bottom, left to right).
    Boxes which have centres around the same height are treated as a single row

    Parameters:
        text_lines: a list of text line with either (text, bbox) in ground truth or (text, confidence, bbox) for OCR

    Returns:
        output: the text lines in reading order
    """

    # Return blank if text_lines is empty
    if not text_lines:
        return []

    # Gets the height of every bounding box and take the centre (median) value
    median_height = statistics.median([box_height(get_box(line)) for line in text_lines])

    # Get the tolerance in which two box centres are considered the same row
    tolerance = max(8.0, median_height * 0.5)

    # Go through the boxes from top to bottom
    text_lines = sorted(text_lines, key=lambda line: box_centre_y(get_box(line)))

    # Each row is a list of [centre y value, list of text lines in the row]
    rows = []

    # Loop through each line in the text lines from top to bottom
    for line in text_lines:
        # Get the centre y value of a text line
        centre_y = box_centre_y(get_box(line))

        # Find the closest row to the current text line
        best_row = None
        best_distance = None

        # Loop through each row
        for row in rows:
            # Gets the vertical distance between the current line and this row
            distance = abs(centre_y - row[0])

            # If the row is too far away skip it
            if distance > tolerance:
                continue

            # Get the closest row match
            if best_row is None or distance < best_distance:
                best_row = row
                best_distance = distance

        # Start a new row, or add the line to the closest row
        if best_row is None:
            rows.append([centre_y, [line]])
        else:
            # Add the line to the closest row
            best_row[1].append(line)

            # Update the row's centre y value to the average of all its lines
            best_row[0] = statistics.mean([box_centre_y(get_box(row_line)) for row_line in best_row[1]])

    # Sort the rows from top to bottom by their centre y value
    rows.sort(key=lambda row: row[0])

    # Sort each row left to right, and join all the rows together
    output = []
    for row in rows:
        row[1].sort(key=lambda line: get_box(line)[0])
        output += row[1]

    # Return the rows with natural reading order
    return output
