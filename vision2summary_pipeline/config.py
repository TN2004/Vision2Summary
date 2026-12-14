"""
Setup configuration for the Vision2Summary project.
"""


from pathlib import Path

# Define Tesseract paths
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA_PATH = r"C:\Program Files\Tesseract-OCR\tessdata"


# Define Directories

# Define the Project and Pipeline Directories
PIPELINE_PATH = Path(__file__).parent
PROJECT_PATH = PIPELINE_PATH.parent

# Define the Datasets and Outputs Directories
DATASETS_PATH = PROJECT_PATH / 'datasets'
OUTPUT_PATH = PROJECT_PATH / 'outputs'

# Define the Benchmarks, Evaluation, and Test Directories for Datasets
BENCHMARKS_PATH = DATASETS_PATH / 'benchmark_datasets'
EVALUATION_PATH = DATASETS_PATH / 'evaluation_datasets'
TEST_PATH = DATASETS_PATH / 'test_datasets'

# Benchmark Datasets
FUNSD_DATASET_PATH = BENCHMARKS_PATH / 'funsd_dataset'
ICDAR_DATASET_PATH = BENCHMARKS_PATH / 'icdar_2019_sroie_dataset'
RDCL_DATASET_PATH = BENCHMARKS_PATH / 'rdcl2019_evaluation_dataset'

# Define the Benchmarks, Evaluation, and Test Directories for Outputs
BENCHMARKS_OUTPUT_PATH = OUTPUT_PATH / 'benchmarks'
EVALUATION_OUTPUT_PATH = OUTPUT_PATH / 'evaluation'
TEST_OUTPUT_PATH = OUTPUT_PATH / 'test'

# Define LLM Models
QWEN = "qwen2.5vl:3b"
GEMMA = "gemma3:4b"

# Define image side for LLMs
MAX_LLM_IMAGE_SIDE = 1536
RETRY_LLM_IMAGE_SIDE = 1024

# List of valid image extensions
EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif')
