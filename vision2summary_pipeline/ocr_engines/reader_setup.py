"""
Define OCR readers for Tesseract, EasyOCR, and PaddleOCR engines.
"""


from config import TESSERACT_PATH, TESSDATA_PATH, PIPELINE_PATH
import os
import sys

# Hide PaddlePaddle's start-up warnings
os.environ["GLOG_minloglevel"] = "2"

import pytesseract
import easyocr
from paddleocr import PaddleOCR


# look in project folder during imports
sys.path.insert(0, str(PIPELINE_PATH))


# Setup Tesseract
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
os.environ["TESSDATA_PREFIX"] = TESSDATA_PATH


# Setup EasyOCR reader and attempt to use GPU
try:
    easyocr_reader = easyocr.Reader(['en'], gpu=True)
    print('EasyOCR using GPU')

except Exception:
    easyocr_reader = easyocr.Reader(['en'], gpu=False)
    print('EasyOCR using CPU')


# Setup PaddleOCR reader and attempt to use GPU
try:
    paddleocr_reader = PaddleOCR(
        use_angle_cls=True,
        lang='en',
        use_gpu=True,
        show_log=False
    )
    print('PaddleOCR using GPU')

except Exception:
    paddleocr_reader = PaddleOCR(
        use_angle_cls=True,
        lang='en',
        use_gpu=False,
        show_log=False
    )
    print('PaddleOCR using CPU')
