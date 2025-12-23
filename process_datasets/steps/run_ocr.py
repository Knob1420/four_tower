import argparse
import base64
import glob
import io
import os
from typing import Optional

from PIL import Image
from openai import OpenAI
from tqdm import tqdm



PROMPT = "识别出图中文字，除了识别结果外不要输出其他任何内容。"


def run_ocr(
    ocr_dir: str,
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 100,
) -> None:
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("API key is required (env OPENAI_API_KEY or --api-key).")
    client = OpenAI(api_key=key, base_url=base_url or os.getenv("OPENAI_BASE_URL"))

    img_names = glob.glob(os.path.join(ocr_dir, "**", "*.jpg"), recursive=True)
    for i, img_name in enumerate(tqdm(img_names, desc="Running OCR", unit="image")):
        try:
            print(i, img_name)
            res_name = os.path.join(ocr_dir, f"{os.path.basename(img_name)[:-4]}.txt")
            if os.path.exists(res_name):
                print(f"skipped {res_name}")
                continue
            pil_img = Image.open(img_name)
            buffered = io.BytesIO()
            pil_img.save(buffered, format="PNG")
            b64_img = base64.b64encode(buffered.getvalue()).decode("utf-8")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                        },
                    ],
                }
            ]
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=1000,
                timeout=timeout,
                temperature=0,
                top_p=1,
            )
            content = response.choices[0].message.content.strip()
            # print("result:\n", content)
            with open(res_name, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as e:
            print(str(e))


def main():
    parser = argparse.ArgumentParser(description="Run OCR on cropped patches.")
    parser.add_argument("--ocr-dir", required=True, help="directory of cropped images")
    parser.add_argument("--model", default="gpt-4o", help="model name")
    parser.add_argument("--api-key", help="OpenAI API key; fallback to env OPENAI_API_KEY")
    parser.add_argument("--base-url", help="OpenAI base URL; fallback to env OPENAI_BASE_URL")
    parser.add_argument("--timeout", type=int, default=100, help="request timeout seconds")
    args = parser.parse_args()
    run_ocr(args.ocr_dir, args.model, args.api_key, args.base_url, args.timeout)


if __name__ == "__main__":
    main()
