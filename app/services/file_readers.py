"""

File readers for various document types.
---------

Handles extraction of text from:

- PDF
- TXT
- Future formats

Used by upload pipeline 
"""

import os
import logging
from typing import Optional

import PyPDF2
import docx
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

logger=logging.getLogger(__name__)

# public API

def extract_text_from_file(file_path: str) -> str:
    """
    Detects file type and extracts text acordingly
    """

    ext=os.path.splitext(file_path)[1].lower()

    if ext== ".pdf":
        return __read_pdf(file_path)
    elif ext==".txt":
        return __read_txt(file_path)
    elif ext==".docx":
        return __read_docx(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    
#TXT Reader

def __read_txt(path: str)-> str:
    try:
        with open(path,"r",encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path,"r",encoding="ISO-8859-1") as f:
            return f.read()
        
##docx Reader

def __read_docx(path:str)-> str:
    try:
        doc=docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        logger.error(f"Failed to read DOCX: {str(e)}")
        return ""

#PDF Reader
def __read_pdf(path:str)-> str:
    text=_extract_pdf_text(path)

    if text.strip():
        return text
    
    logger.warning("⚠️ No extractable text found in PDF. Using OCR fallback..")

    return _ocr_pdf(path)

def __extract_pdf_text(path: str) -> str:
    """Extract text using PyPDF2(fast)"""

    final_text=[]

    try:
        with open(path,"rb") as f:
            reader= PyPDF2.PdfReader(f)

            for page in reader.pages:
                extracted=page.extract_text() or ""
                final_text.append(extracted)
        return "\n".join(final_text)
    
    except Exception as e:
        logger.error(f"❌ PDF extraction failed: {e}")
        return ""
    
def __ocr_pdf(path: str) -> str:
    """OCR Fallback"""

    try:
        images=convert_from_path(path)
        text_blocks=[]

        for idx,img in enumerate(images):
            logger.info(f" Running OCR on page{idx+1}/{len(images)}..")
            text=pytesseract.image_to_string(img)
            text_blocks.append(text)

        return "\n".join(text_blocks)
    except Exception as e:
        logger.error(f"❌ OCR Failed:{str(e)}")
        return ""


