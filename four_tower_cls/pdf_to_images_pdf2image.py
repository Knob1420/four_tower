"""
Convert PDFs to page images without using PyMuPDF (fitz).

Requires:
  - pdf2image
  - poppler (system package) so `pdftoppm` is available
"""
import os
import glob
import logging
import traceback
from pathlib import Path

from pdf2image import convert_from_path
from PIL import Image
from tqdm import tqdm

# Logger setup (reuse the same format as existing scripts)
logger = logging.getLogger("my_app_pdf2image")
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    file_handler = logging.FileHandler("pdf_to_images_pdf2image.log")
    file_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


def pdf_to_images(pdf_path, output_dir, dpi=300):
    """
    Convert a single PDF into page images (jpg).

    Args:
        pdf_path: PDF file path.
        output_dir: Directory to store images.
        dpi: Output resolution; higher = clearer but larger files.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_name = os.path.splitext(os.path.basename(pdf_path))[0]

    # Allow larger images for big datasheets to avoid PIL DecompressionBombError.
    # Raise the limit instead of disabling it entirely for basic safety.
    Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 300_000_000)

    # Convert pages to PIL Images, with fallback to lower DPI on huge pages.
    dpis_to_try = [dpi, 200, 150, 100]
    images = None
    last_error = None
    for curr_dpi in dpis_to_try:
        try:
            images = convert_from_path(pdf_path, dpi=curr_dpi)
            if curr_dpi != dpi:
                logger.warning("超大页面，已降采样到 dpi=%s: %s", curr_dpi, pdf_path)
            break
        except Exception as exc:
            last_error = exc
            logger.warning("当前 dpi=%s 转换失败，将尝试降低分辨率: %s", curr_dpi, pdf_path)
    if images is None:
        raise last_error
    for i_page, pil_img in enumerate(tqdm(images, desc=f"Pages: {output_name}", unit="page"), start=1):
        output_path = os.path.join(output_dir, f"{output_name}_{i_page}.jpg")
        pil_img.save(output_path, "JPEG")
        logger.info("成功转化：%s", output_path)


if __name__ == "__main__":
    # Example usage
    input_pdf = "D:/云尖器件/QFP/QFP-外部-598/封装-QFP-去重"
    output_root_dir = "D:/云尖器件/QFP/外部-输入图片"

    pdf_paths = [
        os.path.abspath(name)
        for name in sorted(glob.glob(os.path.join(input_pdf, "**", "*"), recursive=True))
        if name.lower().endswith((".pdf", ".xps"))
    ]

    for pdf_path in tqdm(pdf_paths, desc="PDFs", unit="pdf"):
        relative_dir = os.path.relpath(os.path.dirname(pdf_path), os.path.abspath(input_pdf))
        try:
            pdf_to_images(pdf_path, os.path.join(output_root_dir, relative_dir))
        except Exception:
            logger.error("转换图片失败,%s", traceback.format_exc())
