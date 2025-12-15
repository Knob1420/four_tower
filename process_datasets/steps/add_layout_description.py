import argparse
import glob
import json
import os
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm


# Ensure repository root is on sys.path so `steps` resolves when run as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from steps.ocr_utils import rects_inte_rects


def normalize_layout_suffix(md_dir: str) -> None:
    layout_names = glob.glob(os.path.join(md_dir, "**", "*.json*"), recursive=True)
    for layout_name in tqdm(layout_names, desc="Normalizing layout files"):
        new_name = ".".join(layout_name.split(".")[:-1]) + ".json"
        if layout_name != new_name:
            os.rename(layout_name, new_name)


def add_layout_description(label_dir: str, md_dir: str, page_id: str = "1") -> None:
    normalize_layout_suffix(md_dir)
    label_names = glob.glob(os.path.join(label_dir, "*.json"))
    for label_name in tqdm(label_names, desc="Attaching layout categories"):
        with open(label_name, "r", encoding="utf-8") as f:
            label = json.load(f)

        width, height = label["imageWidth"], label["imageHeight"]
        shape_rrects = np.array([np.array(shape["points"]).reshape(-1) for shape in label["shapes"]])
        if not len(shape_rrects):
            print(f"{label_name} has no shapes.")
            continue
        shape_rrects[:, [0, 2]] = shape_rrects[:, [0, 2]] / width
        shape_rrects[:, [1, 3]] = shape_rrects[:, [1, 3]] / height

        pdf_basename = os.path.basename(label_name)[:-5] + ".pdf"
        layout_name = os.path.join(md_dir, pdf_basename, "debug", f"{page_id}.json")
        if not os.path.exists(layout_name):
            print(f"[skip] layout not found for {label_name}")
            continue
        with open(layout_name, "r", encoding="utf-8") as f:
            layout_dets = json.load(f)
        layout_rrects = np.array([np.array(det["rrect"]).reshape(-1) for det in layout_dets])

        _, _, _, _, area, _ = rects_inte_rects(shape_rrects, layout_rrects)
        shape_att_layout_inds = np.argmax(area, axis=1)
        shape_cats = [layout_dets[idx]["category"] for idx in shape_att_layout_inds]
        for i_shape, shape in enumerate(
            tqdm(label["shapes"], desc=f"Shapes {os.path.basename(label_name)}", leave=False)
        ):
            shape["description"] = shape_cats[i_shape]

        with open(label_name, "w", encoding="utf-8") as f:
            json.dump(label, f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Attach layout category to each shape's description field."
    )
    parser.add_argument("--label-dir", required=True, help="a2 directory")
    parser.add_argument("--md-dir", required=True, help="layout detection output directory")
    parser.add_argument("--page-id", default="1", help="page id to read from layout debug json")
    args = parser.parse_args()
    add_layout_description(args.label_dir, args.md_dir, args.page_id)


if __name__ == "__main__":
    main()
