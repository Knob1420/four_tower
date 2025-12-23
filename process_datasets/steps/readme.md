# 操作说明
## 创建环境，打开文件目录

```python
conda create -n test python
pip install -r requirements.txt
````

- 把 a0 里的子目录平铺；校验 imagePath 与文件名一致；写回 imageData，按真实尺寸还原坐标，生成 a1（脚本会显示进度条）

```python
python steps/flatten_and_fix.py --input-dir labels/SOP_1129_a0 --output-dir labels/SOP_1129_a1
python steps/flatten_and_fix.py --input-dir labels/SL/SL-SPL_1201_a0
python steps/flatten_and_fix.py --input-dir labels/SR/SR_1201_a0/SR-已完成 --output-dir labels/SR/SR_1201_a1

````

- 用 a1 的框裁剪出子图，命名为 原图名_序号.jpg，统一补编号前缀，放到 ocr 目录（带进度条提示）。

```python
python steps/crop_for_ocr.py --input-dir labels/SOP_1129_a1 --output-dir labels/SOP_1129_a1_ocr
python steps/crop_for_ocr.py --input-dir labels/SL/SL-SPL_1201_a1 --output-dir labels/SL/SL-SPL_1201_a1_ocr
python steps/crop_for_ocr.py --input-dir labels/SR/SR_1201_a1 --output-dir labels/SR/SR_1201_a1_ocr
````

- 遍历 ocr 子图，调用 OpenAI 模型识别，输出同名 txt；已存在则跳过（脚本运行时有进度条）。

```python
python steps/run_ocr.py --ocr-dir labels/SOP_1129_a1_ocr --model gpt-4o --api-key sk-ITbrL7r445hqhrq9sjFpUv6ojDcj3F5rV1BNjkruA6tWPmDk --base-url https://openai.sohoyo.io/v1
python steps/run_ocr.py --ocr-dir labels/SL/SL-SPL_1201_a1_ocr --model gpt-4o --api-key sk-ITbrL7r445hqhrq9sjFpUv6ojDcj3F5rV1BNjkruA6tWPmDk --base-url https://openai.sohoyo.io/v1
python steps/run_ocr.py --ocr-dir labels/SR/SR_1201_a1_ocr --model gpt-4o --api-key sk-ITbrL7r445hqhrq9sjFpUv6ojDcj3F5rV1BNjkruA6tWPmDk --base-url https://openai.sohoyo.io/v1
````

- 人工修订 txt 修改gptocr的文件 至 labels/SOP_1129_a1_ocr_fixed 主要检查图片和txt识别文本的对应关系。

```python
python steps/map_params.py --input-dir labels/SOP_1129_a1 --valid-ocr-dir labels/SOP_1129_a1_ocr_fixed --param-template 器件参数模板1201.xlsx --pkg-type SOP --output-dir labels/SOP_1129_a2
````

- 把 a2 中 need_fix=True 的 json+jpg 复制到 a2_fixed，便于人工修，等到修完以后可以删除 fix 文件，重新运行此文件，确保没有需要再修改的（支持进度条）。

```python
python steps/export_need_fix.py --input-dir labels/SOP_1129_a2 --output-dir labels/SOP_1129_a2_fixed
````

- 把人工修好的 a2_fixed 写回 a2，并把 need_fix 重置为 False，此处主要是修正的是厂家名字，本地有个维护表，该映射将识别的非标准映射到标准的图片大小写厂家名字，如果说缺失值需要用 labelme 打开文件，补上该值。
打开方式为
```bash
conda activate test
labelme /Users/luocheng/Desktop/process_datasets/labels/SOP_1129_a2_fixed
````

```python
python steps/import_fixed_back.py --fixed-dir labels/SOP_1129_a2_fixed --target-dir labels/SOP_1129_a2
````

- 读取布局检测 md_dir/<pdf>/debug/1.json，按交并最大匹配布局框，把其 category 写入 shape 的 description，结束后 /Users/luocheng/Desktop/process_datasets/labels/SOP_1129_a2 即为输出结果（同样会展示进度条）。

```python
python steps/add_layout_description.py --label-dir labels/SOP_1129_a2 --md-dir labels/SOP_1129_output --page-id 1
````
