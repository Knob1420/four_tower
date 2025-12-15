import argparse
import copy
import glob
import json
import os
import re
import shutil

import numpy as np
import pandas as pd
from PIL import Image


def convert_superscript_subscript(text: str) -> str:
    conversion_map = {
        "₀": "0",
        "₁": "1",
        "₂": "2",
        "₃": "3",
        "₄": "4",
        "₅": "5",
        "₆": "6",
        "₇": "7",
        "₈": "8",
        "₉": "9",
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "ₐ": "a",
        "ₑ": "e",
        "ₕ": "h",
        "ᵢ": "i",
        "ⱼ": "j",
        "ₖ": "k",
        "ₗ": "l",
        "ₘ": "m",
        "ₙ": "n",
        "ₒ": "o",
        "ₚ": "p",
        "ᵣ": "r",
        "ₛ": "s",
        "ₜ": "t",
        "ᵤ": "u",
        "ᵥ": "v",
        "ₓ": "x",
        "₋": "-",
        "₊": "+",
        "₌": "=",
        "₍": "(",
        "₎": ")",
        "ᴬ": "A",
        "ᴮ": "B",
        "ᴰ": "D",
        "ᴱ": "E",
        "ᴳ": "G",
        "ᴴ": "H",
        "ᴵ": "I",
        "ᴶ": "J",
        "ᴷ": "K",
        "ᴸ": "L",
        "ᴹ": "M",
        "ᴺ": "N",
        "ᴼ": "O",
        "ᴾ": "P",
        "ᴿ": "R",
        "ᵀ": "T",
        "ᵁ": "U",
        "ⱽ": "V",
        "ᵂ": "W",
        "ᵃ": "a",
        "ᵇ": "b",
        "ᶜ": "c",
        "ᵈ": "d",
        "ᵉ": "e",
        "ᶠ": "f",
        "ᵍ": "g",
        "ʰ": "h",
        "ⁱ": "i",
        "ʲ": "j",
        "ᵏ": "k",
        "ˡ": "l",
        "ᵐ": "m",
        "ⁿ": "n",
        "ᵒ": "o",
        "ᵖ": "p",
        "ʳ": "r",
        "ˢ": "s",
        "ᵗ": "t",
        "ᵘ": "u",
        "ᵛ": "v",
        "ʷ": "w",
        "ˣ": "x",
        "ʸ": "y",
        "ᶻ": "z",
        "⁺": "+",
        "⁻": "-",
        "⁼": "=",
        "⁽": "(",
        "⁾": ")",
    }
    pattern = re.compile("|".join(re.escape(char) for char in conversion_map.keys()))

    def replace_match(match):
        return conversion_map[match.group()]

    return pattern.sub(replace_match, text)


KW_TO_VENDOR = {
    'TMI': 'TOLL Microelectronic',
    'MICRON': 'Micron',
    'GT': 'Giantec Semiconductor',
    'NEWCCSEMI': 'NewCo Semi',
    'NEWCO SEMI': 'NewCo Semi',
    "MURATA": "muRata",
    "AVX": "AVX",
    "KEMET": "KEMET",
    "YAGEO": "YAGEO",
    "WALSON": "PSA",
    "WALSIN": "PSA",
    "AMOTECH": "AMO|AMOTECH",
    "TDK": "TDK",
    "TAIYO YUDEN": "TAIYO YUDEN",
    "SAMSUNG": "SAMSUNG",
    "富捷": "FOSAN SEMICONDUCTOR",
    "ST": "ST",
    "JIT": "PAN JIT",
    "PANJIE": "PAN JIT",
    "THORN": "THORN",
    "MDD": "MDD",
    "DIODES": "DIODES",
    "BORN": "BORN",
    "RUILON": "RUILON",
    "ONSEMI": "onsemi",
    "SEMTECH": "SEMTECH",
    "KUU": "KUU",
    "永裕泰": "KUU",
    "LRC": "LRC",
    "CEL": "CEL",
    "LGE": "LGE",
    "ROHM": "ROHM",
    "MCC": "MCC",
    "ATMEL": "ATMEL",
    "LINEAR": "LINEAR",
    "AMS": "AMS",
    "NXP": "NXP",
    "SILERGY": "SILERGY",
    "WCH": "WCH",
    "PSEMI": "PSEMI",
}


def load_param_mapping(param_template: str, pkg_type: str) -> dict:
    df_param = pd.read_excel(param_template, sheet_name=pkg_type)
    mapping = {k: v.replace("_max", "") for k, v in dict(df_param[["参数", "参数列表"]].dropna().values).items()}
    mapping["SIZE_CODE"] = "型号"
    param_codes = copy.deepcopy(list(mapping.keys()))
    for k in param_codes:
        if "_" in k:
            mapping[k.replace("_", " ")] = mapping[k]
        if " " in k:
            mapping[k.replace(" ", "_")] = mapping[k]
    return mapping


def map_params(
    input_dir: str, valid_ocr_dir: str, param_template: str, pkg_type: str, output_dir: str
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    param_code_to_key = load_param_mapping(param_template, pkg_type)

    label_names = glob.glob(os.path.join(input_dir, "*.json"))
    txt_names = glob.glob(os.path.join(valid_ocr_dir, "*.txt"))
    txt_bn_to_obn = {
        "_".join(os.path.basename(txt_name).split("_")[1:]): os.path.basename(txt_name)
        for txt_name in txt_names
    }

    num_need_fix = 0
    for label_name in label_names:
        need_fix = False
        with open(label_name, "r", encoding="utf-8") as f:
            label = json.load(f)
        img_name = label_name[:-5] + ".jpg"
        Image.open(img_name)  # ensure file exists

        final_shapes = []
        num_shapes = len(label["shapes"])
        pad_width = len(str(num_shapes)) if num_shapes else 1
        for i_shape, shape in enumerate(label["shapes"]):
            txt_bn = f"{os.path.basename(img_name[:-4])}_{str(i_shape).zfill(pad_width)}.txt"
            if txt_bn not in txt_bn_to_obn:
                print(f"{txt_bn} does not exist.")
                need_fix = True
                num_need_fix += 1
                rec_text = "?"
            else:
                txt_obn = txt_bn_to_obn[txt_bn]
                with open(os.path.join(valid_ocr_dir, txt_obn), encoding="utf-8") as f:
                    rec_text = convert_superscript_subscript(f.read())
                    rec_text = rec_text.strip()
                    rec_text = re.sub(r"\s*\n+\s*", "|", rec_text)
                    rec_text = rec_text.replace("+-", "±")

            normalized_label = shape["label"].replace("VENDOR_NAME", "VENDOR NAME")
            label_upper = shape["label"].upper()
            if "VENDOR NAME" in normalized_label and len(
                normalized_label.replace("VENDOR NAME", "").strip()
            ) > 0:
                vendor_matches = [key for key in KW_TO_VENDOR.keys() if key.upper() in label_upper]
                if vendor_matches:
                    vendor_kw = vendor_matches[0]
                    param_codes, rec_text = ["VENDOR NAME"], KW_TO_VENDOR[vendor_kw]
                else:
                    print(
                        f"vendor kw not found in {label_name} for label {shape['label']}; text={rec_text}"
                    )
                    param_codes = ["VENDOR NAME"]
                    need_fix = True
                    num_need_fix += 1
            elif "P" in shape["label"] and "阴极" in shape["label"]:
                param_codes, rec_text = ["P"], "阴极"
            else:
                param_codes = list(
                    map(
                        lambda x: x.strip(),
                        shape["label"].replace("N，32", "N").replace("，", ",").replace("&", ",").split(","),
                    )
                )

            for param_code in param_codes:
                final_shape = copy.deepcopy(shape)
                if param_code not in param_code_to_key:
                    print(
                        f"invalid param code {param_code} in {label_name}; text={rec_text}"
                    )
                    final_shape["label"] = f"{param_code}? {rec_text}"
                    need_fix = True
                    num_need_fix += 1
                else:
                    final_shape["label"] = f"{param_code_to_key[param_code]}, {rec_text}"
                final_shapes.append(final_shape)

        label["shapes"] = final_shapes
        label["need_fix"] = need_fix
        with open(os.path.join(output_dir, os.path.basename(label_name)), "w", encoding="utf-8") as f:
            json.dump(label, f, ensure_ascii=False)
        shutil.copy(img_name, os.path.join(output_dir, os.path.basename(img_name)))

    print(f"Need to fix {num_need_fix} shapes.")


def main():
    parser = argparse.ArgumentParser(description="Map OCR text to parameters and produce a2 labels.")
    parser.add_argument("--input-dir", required=True, help="a1 directory")
    parser.add_argument("--valid-ocr-dir", required=True, help="validated OCR txt directory")
    parser.add_argument("--param-template", required=True, help="xlsx template path")
    parser.add_argument("--pkg-type", required=True, help="sheet name for the package type")
    parser.add_argument("--output-dir", required=True, help="a2 output directory")
    args = parser.parse_args()
    map_params(
        input_dir=args.input_dir,
        valid_ocr_dir=args.valid_ocr_dir,
        param_template=args.param_template,
        pkg_type=args.pkg_type,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
