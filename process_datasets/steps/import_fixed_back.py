import argparse
import glob
import json
import os
import shutil
from tqdm import tqdm




def import_fixed_back(fixed_dir: str, target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    fixed_label_names = glob.glob(os.path.join(fixed_dir, "*.json"))
    for label_name in tqdm(fixed_label_names, desc="Importing fixed labels", unit="file"):
        with open(label_name, "r", encoding="utf-8") as f:
            label = json.load(f)
        label["need_fix"] = False
        with open(
            os.path.join(target_dir, os.path.basename(label_name)),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(label, f, ensure_ascii=False)
        img_name = label_name[:-5] + ".jpg"
        if os.path.exists(img_name):
            shutil.copy(img_name, os.path.join(target_dir, os.path.basename(img_name)))


def main():
    parser = argparse.ArgumentParser(
        description="Import manually fixed labels back to a2 and reset need_fix flag."
    )
    parser.add_argument("--fixed-dir", required=True, help="a2_fixed directory")
    parser.add_argument("--target-dir", required=True, help="a2 directory to overwrite")
    args = parser.parse_args()
    import_fixed_back(args.fixed_dir, args.target_dir)


if __name__ == "__main__":
    main()
