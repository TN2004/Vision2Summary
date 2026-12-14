"""
Image preprocessing before OCR (greyscale and denoising).
"""

import cv2


def pre_greyscale(img):
    """
    Converts the image to greyscale

    Parameters:
        img: image as a numpy array

    Returns:
        greyscaled: the greyscaled image
    """

    # Convert the image to greyscale
    greyscaled = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Returned greyscaled image
    return greyscaled


def pre_denoise(img):
    """
    Removes noise from the image

    Parameters:
        img: image as a numpy array

    Returns:
        denoised: the denoised image
    """

    # Denoise the grayscale image
    denoised = cv2.fastNlMeansDenoising(img, h=10, templateWindowSize=7, searchWindowSize=21)

    # Returned denoised image
    return denoised


def preprocess_image(img_path):
    """
    Applies preprocessing techniques of greyscale and denoising to an image

    Parameters:
        img_path: image path

    Returns:
        processed: preprocessed image as a numpy array
    """

    # Reads the image path
    img = cv2.imread(str(img_path))

    # Checks if image was able to be read
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")

    # Apply preprocessing techniques
    greyscaled_img = pre_greyscale(img)
    processed_img = pre_denoise(greyscaled_img)

    # Returned processed image
    return processed_img