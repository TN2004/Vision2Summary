"""
Contains functions for obtaining the paths for datasets, images, and ground truth files and directories.
"""


from config import EXTENSIONS


def get_all_dataset_paths(parent_dataset_path):
    """
    Obtain list of all dataset paths in the parent dataset directory

    Parameters:
        parent_dataset_path: Path to the parent directory containing all datasets
    
    Returns:
        List[Path]: A list of paths to the dataset directories
    """

    # Return dataset paths that are directories
    return [dataset_path for dataset_path in parent_dataset_path.iterdir() if dataset_path.is_dir()]


def get_image_directories(dataset_path):
    """
    Obtain the path to the images directory within a dataset

    Parameters:
        dataset_path: Path to the dataset directory
    
    Returns:
        image_dir: Path to the images directory
    """

    # Return the path to the images directory within the dataset
    image_dir = dataset_path / 'images'

    # Return image directory
    return image_dir


def get_ground_truth_directories(dataset_path):
    """
    Obtain the path to the ground truth directory within a dataset

    Parameters:
        dataset_path: Path to the dataset directory
    
    Returns:
        ground_truth_dir: Path to the ground truth directory
    """

    # Return the path to the ground truth directory within the dataset
    ground_truth_dir = dataset_path / 'ground_truth'
    # Ensure the ground truth directory exists and raise an error otherwise
    if not ground_truth_dir.exists():
        raise ValueError(f"Ground truth directory does not exist in {dataset_path}.")

    # Return ground truth directory
    return ground_truth_dir


def find_images(dataset_path):
    """
    Obtain image paths within an image directory of a dataset

    Parameters:
        dataset_path: Path to the dataset directory
    
    Returns:
        images: List of image paths
    """

    # Get the path to the images directory within the dataset
    image_dir = get_image_directories(dataset_path)

    # Ensure the image path is valid and add to list of images
    images = []
    for img in image_dir.iterdir():
        if img.name.lower().endswith(EXTENSIONS):
            images.append(img)

    # Return the list of image paths
    return images
