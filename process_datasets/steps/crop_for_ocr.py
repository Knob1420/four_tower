import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

from tqdm import tqdm



def add_idx_to_ocr_imgs(ocr_dir: str) -> None:
    img_names = glob.glob(os.path.join(ocr_dir, "*.jpg"))
    img_basenames = [os.path.basename(name) for name in img_names]
    indexed = [
        x.split("_")[0].isnumeric()
        and len(x.split("_")[0]) == len(str(len(img_names)))
        for x in img_basenames
    ]
    for i, name in enumerate(tqdm(img_names, desc="Indexing OCR crops")):
        if not indexed[i]:
            prefix = str(i).zfill(len(str(len(img_names))))
            os.rename(
                name, os.path.join(os.path.dirname(name), f"{prefix}_{os.path.basename(name)}")
            )
            png_name = name[:-4] + ".png"
            if os.path.exists(png_name):
                os.rename(
                    png_name,
                    os.path.join(
                        os.path.dirname(png_name), f"{prefix}_{os.path.basename(png_name)}"
                    ),
                )
            txt_name = name[:-4] + ".txt"
            if os.path.exists(txt_name):
                os.rename(
                    txt_name,
                    os.path.join(
                        os.path.dirname(txt_name), f"{prefix}_{os.path.basename(txt_name)}"
                    ),
                )


def remove_idx_to_ocr_imgs(ocr_dir: str) -> None:
    img_names = glob.glob(os.path.join(ocr_dir, "*.jpg"))
    img_basenames = [os.path.basename(name) for name in img_names]
    indexed = [
        x.split("_")[0].isnumeric()
        and len(x.split("_")[0]) == len(str(len(img_names)))
        for x in img_basenames
    ]
    for i, name in enumerate(tqdm(img_names, desc="Removing OCR indices")):
        if indexed[i]:
            stripped = "_".join(os.path.basename(name).split("_")[1:])
            os.rename(name, os.path.join(os.path.dirname(name), stripped))
            png_name = name[:-4] + ".png"
            if os.path.exists(png_name):
                os.rename(
                    png_name, os.path.join(os.path.dirname(png_name), stripped)
                )
            txt_name = name[:-4] + ".txt"
            if os.path.exists(txt_name):
                os.rename(
                    txt_name, os.path.join(os.path.dirname(txt_name), stripped)
                )


def crop_for_ocr(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    remove_idx_to_ocr_imgs(output_dir)
    label_names = glob.glob(os.path.join(input_dir, "*.json"))
    for label_name in tqdm(label_names, desc="Cropping OCR patches"):
        with open(label_name, "r", encoding="utf-8") as f:
            label = json.load(f)
        img_name = label_name[:-5] + ".jpg"
        pil_img = Image.open(img_name)
        num_shapes = len(label["shapes"])
        pad_width = len(str(num_shapes)) if num_shapes else 1
        shapes_iter = tqdm(
            label["shapes"],
            desc=f"Shapes {os.path.basename(label_name)}",
            leave=False,
        )
        for i_shape, shape in enumerate(shapes_iter):
            xmin, ymin, xmax, ymax = np.array(shape["points"]).reshape(-1)
            if xmin > xmax:
                xmin, xmax = xmax, xmin
            if ymin > ymax:
                ymin, ymax = ymax, ymin
            cropped_img = pil_img.crop((xmin, ymin, xmax, ymax))
            i_shape_str = str(i_shape).zfill(pad_width)
            cropped_img.save(
                os.path.join(
                    output_dir,
                    f"{os.path.basename(img_name[:-4])}_{i_shape_str}.jpg",
                )
            )
    add_idx_to_ocr_imgs(output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Crop OCR patches from a1 labels into ocr_dir."
    )
    parser.add_argument("--input-dir", required=True, help="a1 directory (json+jpg)")
    parser.add_argument("--output-dir", required=True, help="ocr_dir for patches")
    args = parser.parse_args()
    crop_for_ocr(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
