import argparse
import base64
import glob
import io
import json
import os
import shutil

import numpy as np
from PIL import Image
from tqdm import tqdm

def flatten_dir(path: str, pattern: str) -> None:
    """Move matched files from subdirectories into the root of path."""
    names = glob.glob(os.path.join(path, "**", pattern), recursive=True)
    for name in names:
        dst = os.path.join(path, os.path.basename(name))
        if name != dst:
            os.rename(name, dst)


def process_labels(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    flatten_dir(input_dir, "*.json")
    flatten_dir(input_dir, "*.jpg")

    label_names = glob.glob(os.path.join(input_dir, "*.json"))
    for label_name in tqdm(label_names, desc="Processing labels", unit="file"):
        with open(label_name, "r", encoding="utf-8") as f:
            label = json.load(f)
        img_name = label_name[:-5] + ".jpg"
        if os.path.basename(img_name) != os.path.basename(label.get("imagePath", "")):
            print(f"[skip] imagePath mismatch: {label_name}")
            continue
        pil_img = Image.open(img_name)

        buffered = io.BytesIO()
        pil_img.save(buffered, format="PNG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        label["imageData"] = img_b64

        ratio = label["imageWidth"] / pil_img.width
        for shape in label["shapes"]:
            shape["points"] = (np.array(shape["points"]) / ratio).tolist()
        label["imageWidth"] = pil_img.width
        label["imageHeight"] = pil_img.height

        with open(
            os.path.join(output_dir, os.path.basename(label_name)),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(label, f, ensure_ascii=False)
        shutil.copy(img_name, os.path.join(output_dir, os.path.basename(img_name)))


def main():
    parser = argparse.ArgumentParser(
        description="Flatten labelme dataset and normalize coordinates to image size."
    )
    parser.add_argument("--input-dir", required=True, help="a0 directory")
    parser.add_argument("--output-dir", required=True, help="a1 directory")
    args = parser.parse_args()
    process_labels(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
