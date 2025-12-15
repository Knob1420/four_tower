import argparse
import glob
import json
import os
import shutil
from tqdm import tqdm



def export_need_fix(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    label_names = glob.glob(os.path.join(input_dir, "*.json"))
    for label_name in tqdm(label_names, desc="Exporting need-fix labels", unit="file"):
        with open(label_name, "r", encoding="utf-8") as f:
            label = json.load(f)
        if label.get("need_fix"):
            with open(
                os.path.join(output_dir, os.path.basename(label_name)),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(label, f, ensure_ascii=False)
            img_name = label_name[:-5] + ".jpg"
            shutil.copy(img_name, os.path.join(output_dir, os.path.basename(img_name)))


def main():
    parser = argparse.ArgumentParser(
        description="Export need-fix labels and images to a separate directory."
    )
    parser.add_argument("--input-dir", required=True, help="a2 directory")
    parser.add_argument("--output-dir", required=True, help="a2_fixed directory")
    args = parser.parse_args()
    export_need_fix(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
