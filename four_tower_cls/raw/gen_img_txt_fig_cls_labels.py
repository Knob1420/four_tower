# -*- coding: utf-8 -*-
import json
import os, cv2
import glob, shutil
import random, copy
import numpy as np
import imagehash
from PIL import Image
from sklearn.metrics.pairwise import pairwise_distances
from tqdm import tqdm 
from ocr_utils import extend_lists, rects_inte_rects, rects_to_rect, rects_area
import networkx as nx
from itertools import compress
import piexif, hashlib
import fitz

# ==============================================================================
# 1. 配置
# ==============================================================================

# --- 脚本1配置 (数据源) ---
typed_labeled_page_dirs = {
    'QFN': ['/mnt/data1/dy/OCR/yj/labels/total/QFN/内部QFN', '/mnt/data1/dy/OCR/yj/labels/total/QFN/外部QFN/rule_score',
            '/mnt/data1/dy/OCR/yj/labels/total/QFN/外部QFN/rule_prefix'],
    'OQFN': ['/mnt/data1/dy/OCR/yj/labels/total/QFN/来源外部QFP'],
    'SC': ['/mnt/data1/dy/OCR/yj/labels/total/SC/内部SC','/mnt/data1/dy/OCR/yj/labels/total/SC/外部SC'],
    'QFP':['/mnt/data1/dy/OCR/yj/labels/total/QFP/外部QFP','/mnt/data1/dy/OCR/yj/labels/total/QFP/内部QFP'],
    'OQFP': ['/mnt/data1/dy/OCR/yj/labels/total/QFP/来源内部QFN','/mnt/data1/dy/OCR/yj/labels/total/QFP/来源外部QFN'],
    'SF':['/mnt/data1/dy/OCR/yj/labels/total/SF/内部SF'],
    'SD':['/mnt/data1/dy/OCR/yj/labels/total/SD/外部SD','/mnt/data1/dy/OCR/yj/labels/total/SD/内部SD'],
    # 'SOP':['/mnt/data1/dy/OCR/yj/labels/total/SOP/内部SOP','/mnt/data1/dy/OCR/yj/labels/total/SOP/来源内部QFN',
    #         '/mnt/data1/dy/OCR/yj/labels/total/SOP/来源内部SD','/mnt/data1/dy/OCR/yj/labels/total/SOP/来源外部QFN',
    #         '/mnt/data1/dy/OCR/yj/labels/total/SOP/来源外部QFP','/mnt/data1/dy/OCR/yj/labels/total/SOP/来源外部SD'],
    'SOP':['/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/train/data/内部SOP'],
    'SL':['/mnt/data1/dy/OCR/yj/labels/total/SL/内部SL/SLnew','/mnt/data1/dy/OCR/yj/labels/total/SL/内部SL/SPLnew'],
    'SR':['/mnt/data1/dy/OCR/yj/labels/total/SR/来源内部SD','/mnt/data1/dy/OCR/yj/labels/total/SR/来源内部SL'],
    'SX':['/mnt/data1/dy/OCR/yj/labels/total/SX/内部-SX-1120new'],
    'BGA':['/mnt/data1/dy/OCR/yj/labels/total/BGA/来源内部QFN','/mnt/data1/dy/OCR/yj/labels/total/BGA/来源外部QFN','/mnt/data1/dy/OCR/yj/labels/total/BGA/来源外部QFP'],
    'DFN':['/mnt/data1/dy/OCR/yj/labels/total/DFN/来源内部QFN','/mnt/data1/dy/OCR/yj/labels/total/DFN/来源内部SD',
            '/mnt/data1/dy/OCR/yj/labels/total/DFN/来源外部QFN','/mnt/data1/dy/OCR/yj/labels/total/DFN/来源外部QFP','/mnt/data1/dy/OCR/yj/labels/total/DFN/来源内部SOP'],
    'DIP':['/mnt/data1/dy/OCR/yj/labels/total/DIP/来源内部QFN','/mnt/data1/dy/OCR/yj/labels/total/DIP/来源外部QFN',
        '/mnt/data1/dy/OCR/yj/labels/total/DIP/来源外部QFP','/mnt/data1/dy/OCR/yj/labels/total/DIP/来源内部SOP'],
    'PLCC':['/mnt/data1/dy/OCR/yj/labels/total/DIP/来源内部QFN','/mnt/data1/dy/OCR/yj/labels/total/DIP/来源外部QFN',
        '/mnt/data1/dy/OCR/yj/labels/total/DIP/来源外部QFP'],
    'TSR':["/mnt/data1/dy/OCR/yj/SR_pdf_unique_img_temp"]
    }

typed_md_dirs = {
    'QFN': ['/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered', '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered',
            '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered'],
    'OQFN': ['/mnt/data1/dy/OCR/yj/封装-QFP-去重_output'],
    'SC': ['/mnt/data1/dy/OCR/yj/SC/SC_output_unique_filtered', '/mnt/data1/dy/OCR/yj/SC/封装-SC-去重-714_output/SC-去重'],
    'QFP': ['/mnt/data1/dy/OCR/yj/封装-QFP-去重_output','/mnt/data1/dy/OCR/yj/QFP/QFP_output_unique_filtered'],
    'OQFP': ['/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered'],
    'SF':['/mnt/data1/dy/OCR/yj/内部-SF去重-未过滤_output'],
    'SD':['/mnt/data1/dy/OCR/yj/封装-SD-去重-1887_output/封装-SD-去重','/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤_output'],
    # 'SOP':['/mnt/data1/dy/OCR/yj/内部_SOP_去重_output','/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered',
    #         '/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤_output','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered',
    #         '/mnt/data1/dy/OCR/yj/封装-QFP-去重_output','/mnt/data1/dy/OCR/yj/封装-SD-去重-1887_output/封装-SD-去重'],
    'SOP':['/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/train/data/内部_SOP_去重_output'],
    'SL':['/mnt/data1/dy/OCR/yj/内部-SL_pdf_unique_output','/mnt/data1/dy/OCR/yj/内部-SPL_pdf_unique_output'],
    'SR':['/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤_output','/mnt/data1/dy/OCR/yj/内部-SL_pdf_unique_output'],
    'SX':['/mnt/data1/dy/OCR/yj/内部-SX_pdf_unique_output'],
    'BGA':['/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered','/mnt/data1/dy/OCR/yj/封装-QFP-去重_output'],
    'DFN':['/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered','/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤_output',
            '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered','/mnt/data1/dy/OCR/yj/封装-QFP-去重_output','/mnt/data1/dy/OCR/yj/内部_SOP_去重_output'],
    'DIP':['/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered',
        '/mnt/data1/dy/OCR/yj/封装-QFP-去重_output','/mnt/data1/dy/OCR/yj/内部_SOP_去重_output'],
    'PLCC':['/mnt/data1/dy/OCR/yj/MLF_output_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_output_unique_filtered',
        '/mnt/data1/dy/OCR/yj/封装-QFP-去重_output'],
    'TSR':["/mnt/data1/dy/OCR/yj/SR_pdf_unique_output"]
    }
typed_doc_dirs = {
    'QFN': ['/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered', '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered',
            '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered'],
    'OQFN': ['/mnt/data1/dy/OCR/yj/QFP/QFP_pdf_unique_filtered'],
    'SC': ['/mnt/data1/dy/OCR/yj/SC/SC_pdf_unique_filtered', '/mnt/data1/dy/OCR/yj/SC/封装-SC-去重-714/SC-去重'],
    'QFP':['/mnt/data1/dy/OCR/yj/封装-QFP-去重','/mnt/data1/dy/OCR/yj/QFP/QFP_pdf_unique_filtered'],
    'OQFP': ['/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered', '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered'],
    'SF':['/mnt/data1/dy/OCR/yj/内部-SF去重-未过滤'],
    'SD':['/mnt/data1/dy/OCR/yj/封装-SD-去重-1887','/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤'],
    # 'SOP':['/mnt/data1/dy/OCR/yj/内部_SOP_去重','/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered',
    #         '/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered',
    #         '/mnt/data1/dy/OCR/yj/封装-QFP-去重','/mnt/data1/dy/OCR/yj/封装-SD-去重-1887'],
    'SOP':['/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/train/data/内部_SOP_去重'],
    'SL':['/mnt/data1/dy/OCR/yj/内部-SL_pdf_unique','/mnt/data1/dy/OCR/yj/内部-SPL_pdf_unique'],
    'SR':['/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤','/mnt/data1/dy/OCR/yj/内部-SL_pdf_unique'],
    'SX':['/mnt/data1/dy/OCR/yj/内部-SX_pdf_unique'],
    'BGA':['/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered','/mnt/data1/dy/OCR/yj/封装-QFP-去重'],
    'DFN':['/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered','/mnt/data1/dy/OCR/yj/内部-SD-去重-未过滤',
            '/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered','/mnt/data1/dy/OCR/yj/封装-QFP-去重','/mnt/data1/dy/OCR/yj/内部_SOP_去重'],
    'DIP':['/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered',
        '/mnt/data1/dy/OCR/yj/封装-QFP-去重','/mnt/data1/dy/OCR/yj/内部_SOP_去重'],
    'PLCC':['/mnt/data1/dy/OCR/yj/MLF_pdf_unique_filtered','/mnt/data1/dy/OCR/yj/外部-封装-QFN-去重_pdf_unique_filtered',
        '/mnt/data1/dy/OCR/yj/封装-QFP-去重'],
    'TSR':["/mnt/data1/dy/OCR/yj/SR_pdf_unique"]

    }
typed_labeled_page_rules = {
    'QFN': ['pdf_prefix', 'pdf_score','pdf_prefix'],
    'OQFN': ['pdf_prefix'],
    'SC': ['pdf_prefix','pdf_prefix'],
    'QFP':['pdf_prefix','pdf_prefix'],
    'OQFP': ['pdf_prefix','pdf_prefix'],
    'SF':['pdf_prefix'],
    'SD':['pdf_prefix','pdf_prefix'],
    # 'SOP':['pdf_prefix_suffix','pdf_prefix',
    #         'pdf_prefix','pdf_prefix',
    #         'pdf_prefix','pdf_prefix'],
    'SOP':['pdf_prefix_suffix'],
    'SL':['pdf_prefix','pdf_prefix'],
    'SR':['pdf_prefix','pdf_prefix'],
    'SX':['pdf_prefix'],
    'BGA':['pdf_prefix','pdf_prefix','pdf_prefix'],
    'DFN':['pdf_prefix','pdf_prefix',
            'pdf_prefix','pdf_prefix','pdf_prefix_suffix'],
    'DIP':['pdf_prefix','pdf_prefix',
        'pdf_prefix','pdf_prefix_suffix'],
    'PLCC':['pdf_prefix','pdf_prefix',
        'pdf_prefix'],
    'TSR':['pdf_prefix']
    }

# --- 脚本2及整合配置 ---

# 🚀 修改点: 选择要处理的包类型列表
# PKG_TYPES = ['QFP', 'OQFP', 'QFN', 'OQFN', 'SC','SF','SD','SOP','SL','SR','SX','BGA','DFN','DIP','PLCC'] 
PKG_TYPES = ["SOP"]
# 是否使用图像哈希相似度来划分数据集
USE_HASH_SPLIT = False 

# 训练集比例
TRAIN_RATIO = 1
# 图像哈希大小 (如果 USE_HASH_SPLIT = True)
HASH_SIZE = 16

# --- LLM 训练配置 ---

# 🚀 修改点: 动态生成提示词和文件名
TYPES_STR = "_".join(sorted(PKG_TYPES))
PROMPT_TEMPLATE = (
    f"请对以下文档页面进行分类。\n"
    f"可能的类别是: {', '.join(PKG_TYPES)} 或 NPKG (非上述任何类型)。\n\n"
)
# 输出的JSON文件名
OUTPUT_FOLDER = 'img_txt_fig_cls_1224_SOP'
OUTPUT_TRAIN_JSON = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/train_{TYPES_STR}_cls.json'
OUTPUT_VAL_JSON = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/val_{TYPES_STR}_cls.json'

OUTPUT_IMG_TXT_TRAIN_DIR = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/img_txt_cls/train'
OUTPUT_IMG_TXT_VAL_DIR = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/img_txt_cls/val'
OUTPUT_FIG_TRAIN_DIR = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/fig_cls/train'
OUTPUT_FIG_VAL_DIR = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/fig_cls/val'
OUTPUT_GFIG_TRAIN_DIR = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/gfig_cls/train'
OUTPUT_GFIG_VAL_DIR = f'/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/labels/{OUTPUT_FOLDER}/gfig_cls/val'

for pkg_type in PKG_TYPES + ['NPKG']: 
    os.makedirs(os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_FIG_TRAIN_DIR, pkg_type), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_FIG_VAL_DIR, pkg_type), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_GFIG_TRAIN_DIR, pkg_type), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_GFIG_VAL_DIR, pkg_type), exist_ok=True)
    
# ==============================================================================
# 2. 图像哈希分裂函数
# ==============================================================================

def evaluate_split_quality(train_hashes, test_hashes):
    """评估布尔数组哈希划分质量"""
    train_features = np.array([hash_bool.astype(int) for hash_bool in train_hashes])
    test_features = np.array([hash_bool.astype(int) for hash_bool in test_hashes])
    
    intra_train = pairwise_distances(train_features, metric='hamming').mean()
    intra_test = pairwise_distances(test_features, metric='hamming').mean()
    inter_distance = pairwise_distances(train_features, test_features, metric='hamming').mean()
    
    # 避免除以零
    intra_avg = (intra_train + intra_test) / 2
    quality_ratio = inter_distance / intra_avg if intra_avg > 0 else 0.0
    return quality_ratio


def max_min_distance_split(img_hashes, train_ratio=0.9):
    """
    贪心算法：确保训练集和测试集之间的距离最大化
    """
    features = np.array([hash_bool.astype(int) for hash_bool in img_hashes])
    distance_matrix = pairwise_distances(features, metric='hamming')
    n_train = int(len(img_hashes) * train_ratio)
    
    train_indices = [np.random.randint(0, len(img_hashes))]
    remaining_indices = set(range(len(img_hashes))) - set(train_indices)
    
    while len(train_indices) < n_train:
        best_candidate = None
        best_avg_similarity = -1
        
        for candidate in remaining_indices:
            avg_similarity = np.mean([1 - distance_matrix[candidate, idx] 
                                    for idx in train_indices])
            if avg_similarity > best_avg_similarity:
                best_avg_similarity = avg_similarity
                best_candidate = candidate
        
        if best_candidate is None: 
            best_candidate = list(remaining_indices)[0]

        train_indices.append(best_candidate)
        remaining_indices.remove(best_candidate)
    
    test_indices = list(remaining_indices)
    return train_indices, test_indices

# ==============================================================================
# 3. Llama-Factory JSON 生成函数
# ==============================================================================

def safe_save(source, output_dir, long_name):
    """
    智能保存函数：
    1. 检查 long_name 是否超长 (limit=250 bytes)。
    2. 如果不超长 -> 使用原名保存。
    3. 如果超长 -> 使用 MD5 哈希名保存。
       - 如果是图片 (source是Image对象 或 .jpg路径)，将 long_name 写入 Exif UserComment。
       - 如果是文本 (json/md)，仅哈希重命名。
    """
    # 1. 检查长度
    is_too_long = len(long_name.encode('utf-8')) > 250
    
    # 2. 确定最终文件名
    if is_too_long:
        name_part, ext = os.path.splitext(long_name)
        if not ext: ext = ""
        # 生成哈希名
        hash_name = hashlib.md5(long_name.encode('utf-8')).hexdigest() + ext
        final_name = hash_name
    else:
        final_name = long_name
        
    target_path = os.path.join(output_dir, final_name)

    # 3. 准备 Exif 数据 (仅当超长且为图片时需要)
    exif_bytes = None
    if is_too_long:
        try:
            # UserComment ID is 37510
            exif_dict = {"Exif": {piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(long_name, encoding="unicode")}}
            exif_bytes = piexif.dump(exif_dict)
        except Exception:
            exif_bytes = None

    # 4. 执行保存/拷贝
    try:
        if isinstance(source, Image.Image):
            # source 是 PIL Image 对象 (如 gfig, pil_img)
            if exif_bytes:
                source.save(target_path, exif=exif_bytes, quality=95)
            else:
                source.save(target_path, quality=95)
        
        elif isinstance(source, str):
            # source 是文件路径 (如 pmd_name, pfig_name)
            if is_too_long and source.lower().endswith(('.jpg', '.jpeg')) and exif_bytes:
                # 是图片文件且超长：需要重新打开并写入 Exif
                try:
                    img = Image.open(source)
                    img.save(target_path, exif=exif_bytes, quality=95)
                except Exception as e:
                    # 如果读取失败，降级为直接拷贝
                    shutil.copy(source, target_path)
            else:
                # 是文本文件(json/md) 或 不超长：直接拷贝
                shutil.copy(source, target_path)
                
    except Exception as e:
        print(f"[Error] 保存失败: {target_path} \n 原名: {long_name} \n 错误: {e}")


def page_loading(doc, i_page):
    img_max_side_len = 3000
    page_id = str(i_page+1).zfill(len(str(len(doc))))
    page = doc.load_page(i_page) 
    orig_size = page.rect.width, page.rect.height           
    ratio = img_max_side_len / max(orig_size) 
    pix = page.get_pixmap(matrix=fitz.Matrix(ratio, ratio)) 
    pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)   
    return page_id, pil_img, img   


def create_json_entry(sample, prompt):
    """
    根据样本信息(md路径, 标签等)生成一个Llama-Factory条目
    """
    pmd_name = sample['pmd_name']
    res_dir = sample['res_dir']
    pkg_type = sample['pkg_type']
    
    try:
        with open(pmd_name, 'r', encoding='utf-8') as f:
            md_lines = f.readlines()   
    except Exception as e:
        print(f"  [Error] 无法读取 md: {pmd_name}. {e}")
        return None
    
    fig_lines_full_path = []
    for line in md_lines:
        if line.startswith('![](figures/'):
            img_rel_path = line.strip()[4:-1]
            img_full_path = os.path.join(res_dir, img_rel_path)
            
            if os.path.exists(img_full_path):
                fig_lines_full_path.append(img_full_path)
            else:
                print(f"  [Warning] 图片未找到: {img_full_path}")
    
    md_lines_replaced = ['<image>\n' if line.startswith('![](figures/') else line for line in md_lines]
    md_content = ''.join(md_lines_replaced)
    
    if not fig_lines_full_path and not md_content.strip():
        # print(f"  [Warning] 跳过空样本 (无图无内容): {md_name}")
        return None

    conv = {
        "messages": [
            {"content": "{}{}".format(prompt, md_content), "role": "user"},
            {"content": pkg_type, "role": "assistant"},               
            ],
        "images": fig_lines_full_path, 
        "pmd_name": pmd_name
        }
    return conv


# ==============================================================================
# 4. 主执行逻辑
# ==============================================================================
def main(): 
    use_hash_split = USE_HASH_SPLIT

    # --- 步骤 1: 加载所有相关类型的md目录 ---
    all_md_dirs = []
    for pkg_type in PKG_TYPES:
        dirs = typed_md_dirs.get(pkg_type)
        if dirs:
            all_md_dirs.extend(dirs)
        else:
            print(f"[Warning] 未在 'typed_md_dirs' 中找到 {pkg_type} 的配置")
            
    all_md_dirs = list(set(all_md_dirs)) # 去重
    
    all_doc_dirs = []
    for pkg_type in PKG_TYPES:
        dirs = typed_doc_dirs.get(pkg_type)
        if dirs:
            all_doc_dirs.extend(dirs)
        else:
            print(f"[Warning] 未在 'typed_doc_dirs' 中找到 {pkg_type} 的配置")
            
    all_doc_dirs = list(set(all_doc_dirs)) # 去重

    # --- 步骤 2: 查找所有md文件 ---
    print("正在查找所有 .md 文件...")
    md_names = []
    for md_dir in all_md_dirs: 
        md_names.extend([os.path.join(md_dir, pdf_basename, f'{pdf_basename}.md') for pdf_basename in os.listdir(md_dir)])
        # md_names.extend([name for name in glob.glob(os.path.join(md_dir, '**', '*.md'), recursive=True) if 'debug' not in name])
    
    md_names = list(set(md_names))
    print(f"找到 {len(md_names)} 个唯一的 .md 目录.")
    pdf_prefix_to_md_name = {'.'.join(os.path.basename(name).split('.')[:-2]): name for name in md_names}
  
    
    print("正在查找原始pdf文件...")
    doc_names = []
    for doc_dir in all_doc_dirs: 
        doc_names.extend([name for name in glob.glob(os.path.join(doc_dir, '**'), recursive=True) if name.lower().endswith('.pdf')])
    
    doc_names = list(set(doc_names))
    print(f"找到 {len(doc_names)} 个唯一的原始pdf文件")
    pdf_prefix_to_doc_name = {'.'.join(os.path.basename(name).split('.')[:-1]): name for name in doc_names}
  
    # --- 步骤 3: 构建全局标签映射 ---
    print("正在构建全局标签映射...")
    md_name_to_typed_page_ints = {}
    md_name_to_doc_name = {}
    for pkg_type in PKG_TYPES:
        labeled_page_dirs = typed_labeled_page_dirs.get(pkg_type, [])
        labeled_page_rules = typed_labeled_page_rules.get(pkg_type, [])
        
        if not labeled_page_dirs:
            print(f"[Warning] 未在 'typed_labeled_page_dirs' 中找到 {pkg_type} 的配置")
            continue
            
        # 🚀 修复点 1: 检查目录和规则是否匹配
        if len(labeled_page_dirs) != len(labeled_page_rules):
            print(f"[Error] {pkg_type} 的目录列表 ({len(labeled_page_dirs)}个) 和规则列表 ({len(labeled_page_rules)}个) 数量不匹配。")
            print("  labeled_page_dirs:", labeled_page_dirs)
            print("  labeled_page_rules:", labeled_page_rules)
            print("  将跳过此类型。")
            continue

        for labeled_page_dir, labeled_page_rule in zip(labeled_page_dirs, labeled_page_rules):
            labeled_page_names = glob.glob(os.path.join(labeled_page_dir, '**', '*.jpg'), recursive=True)
            print(f"{pkg_type} {labeled_page_dir} 包含{len(labeled_page_names)}页正样本")

            for page_name in labeled_page_names:
                # 去掉'.jpg'扩展名
                parts = os.path.basename(page_name)[:-4].split("_")
                if 'pdf_prefix' == labeled_page_rule:  
                    pdf_prefix, i_page = '_'.join(parts[:-1]), int(parts[-1])
                elif 'pdf_score' == labeled_page_rule: 
                    pdf_prefix, i_page = '_'.join(parts[2:-4]), int(parts[-1])
                elif 'pdf_prefix_suffix' == labeled_page_rule: 
                    pdf_prefix, i_page = '_'.join(parts[:-1])[:-4], int(parts[-1])
  
                if pdf_prefix not in pdf_prefix_to_md_name:
                    print(f'{pdf_prefix} not found in pdf_prefix_to_md_name')
                    continue
                md_name = pdf_prefix_to_md_name[pdf_prefix]
                if pdf_prefix not in pdf_prefix_to_doc_name:
                    print(f'{pdf_prefix} not found in pdf_prefix_to_doc_name')
                    continue
                doc_name = pdf_prefix_to_doc_name[pdf_prefix]
                md_name_to_doc_name[md_name] = doc_name

                if md_name not in md_name_to_typed_page_ints:
                    md_name_to_typed_page_ints[md_name] = dict()
                md_name_to_typed_page_ints[md_name].update({i_page: pkg_type})
                
    print("全局标签映射构建完成。")

    # --- 步骤 4: 遍历所有文档，收集正负样本 ---
    print(f"开始处理 {len(md_name_to_typed_page_ints)} 个PDF, 分配标签...")
    
    random.seed(42)
    all_samples = [] # 存储 {'md_path': ..., 'label': ..., 'image_path_for_hash': ..., 'res_dir': ...}
    for md_name, typed_page_ints in tqdm(md_name_to_typed_page_ints.items(), desc="处理PDF", unit="pdf"):             
        doc_name = md_name_to_doc_name[md_name]
        pdf_basename = os.path.basename(md_name)[:-3]
        res_dir = os.path.dirname(md_name)
        debug_dir = os.path.join(res_dir, 'debug')
        fig_dir = os.path.join(res_dir, 'figures')

        # 3. 验证路径和获取 page_id 的 zfill 长度
        try:
            assert os.path.exists(res_dir), f"res_dir not found: {res_dir}"
            assert os.path.exists(debug_dir), f"debug_dir not found: {debug_dir}"
            assert os.path.exists(fig_dir), f"fig_dir not found: {fig_dir}"
            debug_files = os.listdir(debug_dir)
            assert len(debug_files) > 0, "debug_dir is empty"
            
            # 用 debug 目录中的文件确定 page_id 的填充长度 (e.g., '005' vs '5')
            page_id_len = len(debug_files[0].split('.')[0])
            
        except Exception as e:
            print(f'Error validating paths for {pdf_prefix}: {e}')
            continue

        # 4. 将收集到的页面整数转换为格式化的 page_id 字符串 (e.g., {5, 8} -> {'005', '008'})
        typed_page_ids = {str(i_page).zfill(page_id_len): pkg_type for i_page, pkg_type in typed_page_ints.items()}

        pmd_basenames = [name for name in os.listdir(debug_dir) if name.endswith('.md')]
        fig_basenames = [name for name in os.listdir(fig_dir)]

        # 5. 只遍历一次该文档的所有页面md
        for pmd_basename in pmd_basenames:
            pmd_name = os.path.join(debug_dir, pmd_basename)
            pmd_page_id = pmd_basename.split('.')[0] # (e.g., '005')
            sample = {
                'pmd_name': pmd_name,
                'pfig_names': [os.path.join(fig_dir, fig_basename) for fig_basename in fig_basenames if fig_basename.split('-')[0]==pmd_page_id],
                'pkg_type': typed_page_ids[pmd_page_id] if pmd_page_id in typed_page_ids else 'NPKG',
                'res_dir': res_dir,
                'doc_name': doc_name,
                # 'abandon_score': 0 if pmd_page_id in typed_page_ids else random.randint(0, 100)/100
            }
            with open(pmd_name.replace('.md', '.json'), 'r', encoding='utf-8') as f:
                layout_dets = json.load(f)
            for i_det, det in enumerate(layout_dets): det['layout_id'] = i_det
            fig_dets = [det for det in layout_dets if det['category']=='figure']
            # fig_rrects = np.array([det['rrect'] for det in fig_dets]).reshape(-1, 4)
            # fig_height, fig_width = fig_rrects[:, 3] - fig_rrects[:, 1], fig_rrects[:, 2] - fig_rrects[:, 0]
            # fig_height, fig_width = np.minimum(fig_height[:, np.newaxis], fig_height), np.minimum(fig_width[:, np.newaxis], fig_width)
            # fig_short = np.where(fig_height < fig_width, fig_height, fig_width)
            # fig_inte_x_min, fig_inte_y_min, fig_inte_x_max, fig_inte_y_max, area, valid = rects_inte_rects(fig_rrects, fig_rrects, return_valid=False)
            # fig_apart_width = np.where(fig_inte_x_min > fig_inte_x_max, fig_inte_x_min - fig_inte_x_max, 0)
            # fig_apart_height = np.where(fig_inte_y_min > fig_inte_y_max, fig_inte_y_min - fig_inte_y_max, 0)
            # fig_inte_width = np.where(fig_inte_x_min < fig_inte_x_max, fig_inte_x_max - fig_inte_x_min, 0)
            # fig_inte_height = np.where(fig_inte_y_min < fig_inte_y_max, fig_inte_y_max - fig_inte_y_min, 0)
            # fig_union_mask = (
            #     (fig_inte_height > fig_height * 0.5) * (fig_apart_width < fig_short * 0.3) + 
            #     (fig_inte_width > fig_width * 0.5) * (fig_apart_height < fig_short * 0.3)
            #     )
            fig_layout_ids = np.array([det['layout_id'] for det in fig_dets])
            fig_union_mask = np.abs((fig_layout_ids[:, np.newaxis] - fig_layout_ids)) <= 1
            fig_union_edges = list(zip(*list(np.where(fig_union_mask))))
            g = nx.Graph()
            g.add_edges_from(fig_union_edges)
            g_comps = [list(a) for a in list(nx.connected_components(g))] 
            grouped_fig_layout_ids = [[fig_dets[i_fig_det]['layout_id'] for i_fig_det in g_comp] for g_comp in g_comps]
            try:
                grouped_fig_rrects = np.array([rects_to_rect(np.array([fig_dets[i_fig_det]['rrect'] for i_fig_det in g_comp])).tolist() for g_comp in g_comps]).reshape(-1, 4)
            except:
                print(sample['doc_name'])
            # print(grouped_fig_rrects)
            gfig_inte_x_min, gfig_inte_y_min, gfig_inte_x_max, gfig_inte_y_max, \
                gfig_inte_area, gfig_inte_valid = rects_inte_rects(grouped_fig_rrects, grouped_fig_rrects, return_valid=True)
            gfig_rrects_area = rects_area(grouped_fig_rrects)
            mask_gfig_sub = (gfig_inte_area / gfig_rrects_area.reshape([-1, 1])) > 0.7
            inds_gfig = np.sum(mask_gfig_sub, axis=1) == 1
            grouped_fig_layout_ids, grouped_fig_rrects = list(compress(grouped_fig_layout_ids, inds_gfig)), list(compress(grouped_fig_rrects.tolist(), inds_gfig))
            sample['grouped_fig_layout_ids'], sample['grouped_fig_rrects'] = grouped_fig_layout_ids, grouped_fig_rrects
            # if 'C1015803_LED驱动_ISL97673IRZ_规格书_RENESAS(瑞萨)_IDTLED驱动规格书.PDF/debug/28' in sample['pmd_name']:
            #     print(mask_gfig_sub)
            #     print(inds_gfig)
            #     print(sample)
            #     print(g_comps)
            #     print(fig_layout_ids)
            #     dd
            all_samples.append(sample)
            
    print(f"--- 样本收集完成. 总计: {len(all_samples)} 个 ---")
    
    # 统计标签分布
    pkg_type_counts = {}
    for s in all_samples:
        pkg_type = s['pkg_type']
        pkg_type_counts[pkg_type] = pkg_type_counts.get(pkg_type, 0) + 1
    print("pkg_type分布:")
    for pkg_type, count in sorted(pkg_type_counts.items()):
        print(f"  {pkg_type}: {count}")

    # --- 步骤 5: 划分训练集和验证集 ---
    train_samples = []
    val_samples = []

    if use_hash_split:
        print("正在使用 [图像哈希] 划分数据集...")
        print("  [!!! 警告 !!!] 当前哈希分裂是基于页面的，这可能导致数据泄露。")
        
        hashable_samples = [s for s in all_samples if s['image_path_for_hash']]
        unhashable_samples = [s for s in all_samples if not s['image_path_for_hash']]
        
        if not hashable_samples:
            print("  [Error] 未找到用于哈希的图片。将使用随机分裂。")
            use_hash_split = False # 退回到随机分裂
        else:
            print(f"找到 {len(hashable_samples)} 个带图片的样本用于哈希...")
            
            img_hashes = []
            valid_hashable_samples = [] # 存储哈希成功的样本
            
            # 🚀 步骤 2: 为哈希计算添加进度条
            for s in tqdm(hashable_samples, desc="计算哈希", unit="img"):
                try:
                    img_hash = imagehash.phash(Image.open(s['image_path_for_hash']), hash_size=HASH_SIZE).hash.flatten()
                    img_hashes.append(img_hash)
                    valid_hashable_samples.append(s)
                except Exception as e:
                    # 在进度条运行时，减少警告打印
                    # print(f"  [Warning] 哈希图片失败 {s['image_path_for_hash']}: {e}")
                    unhashable_samples.append(s) # 哈希失败的也加入随机分配
            
            if not img_hashes:
                 print("  [Error] 所有图片哈希均失败。将使用随机分裂。")
                 use_hash_split = False
            else:
                train_indices, test_indices = max_min_distance_split(np.array(img_hashes), train_ratio=TRAIN_RATIO)
                
                train_hashes = [img_hashes[i] for i in train_indices]
                test_hashes = [img_hashes[i] for i in test_indices]
                quality = evaluate_split_quality(train_hashes, test_hashes)
                print(f"  哈希分裂质量 (越高越好): {quality:.3f}")

                train_samples = [valid_hashable_samples[i] for i in train_indices]
                val_samples = [valid_hashable_samples[i] for i in test_indices]
                
                print(f"正在分配 {len(unhashable_samples)} 个无图/哈希失败样本...")
                random.shuffle(unhashable_samples)
                n_unhashable_train = int(len(unhashable_samples) * TRAIN_RATIO)
                train_samples.extend(unhashable_samples[:n_unhashable_train])
                val_samples.extend(unhashable_samples[n_unhashable_train:])

    if not use_hash_split:
        print("正在使用 [随机] 划分数据集...")
        random.seed(42) # 固定随机种子以便复现
        random.shuffle(all_samples)
        n_train = int(len(all_samples) * TRAIN_RATIO)
        train_samples = all_samples[:n_train]
        val_samples = all_samples[n_train:]
    
    print(f"--- 划分完成 ---")
    print(f"训练集大小: {len(train_samples)}")
    print(f"验证集大小: {len(val_samples)}")

    # --- 步骤 6: 生成 Llama-Factory 训练集 ---
    print(f"--- 正在处理训练集 ---")
    train_pkg_type_counts = {}
    
    for sample in tqdm(train_samples, desc=f"拷贝训练集图片至{OUTPUT_IMG_TXT_TRAIN_DIR}", unit="page"):
        # if sample['abandon_score'] > 0.1:
        #     continue
        pdf_prefix = os.path.basename(sample['res_dir'])[:-4]
        pmd_basename = os.path.basename(sample['pmd_name'])
        layout_basename = pmd_basename.replace('.md', '.json')
        i_page = int(pmd_basename.split('.')[0]) - 1
        pkg_type = sample['pkg_type']
        with fitz.open(sample['doc_name']) as doc:
            page_id, pil_img, img = page_loading(doc, i_page)
        # 🚀 修改点: 使用 safe_save 保存页面主图
        safe_save(pil_img, os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type), f'{pdf_prefix}_{pmd_basename[:-3]}.jpg')
        # 🚀 修改点: 使用 safe_save 拷贝 md (自动处理超长文件名)
        safe_save(sample['pmd_name'], os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type), f'{pdf_prefix}_{pmd_basename}')    
        # 🚀 修改点: 使用 safe_save 拷贝 json
        safe_save(sample['pmd_name'].replace('.md', '.json'), os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type), f'{pdf_prefix}_{layout_basename}') 
        # 🚀 修改点: 使用 safe_save 处理 pfig
        for pfig_name in sample['pfig_names']:
            pfig_basename = os.path.basename(pfig_name)
            safe_save(pfig_name, os.path.join(OUTPUT_FIG_TRAIN_DIR, pkg_type), f'{pdf_prefix}_{pfig_basename}')                    
        # pil_img.save(os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type, f'{pdf_prefix}_{pmd_basename[:-3]}.jpg'))
        # shutil.copy(sample['pmd_name'], os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type, f'{pdf_prefix}_{pmd_basename}'))
        # shutil.copy(sample['pmd_name'].replace('.md', '.json'), os.path.join(OUTPUT_IMG_TXT_TRAIN_DIR, pkg_type, f'{pdf_prefix}_{layout_basename}'))
        # for pfig_name in sample['pfig_names']:
        #     pfig_basename = os.path.basename(pfig_name)
        #     shutil.copy(pfig_name, os.path.join(OUTPUT_FIG_TRAIN_DIR, pkg_type, f'{pdf_prefix}_{pfig_basename}'))
        grouped_fig_layout_ids, grouped_fig_rrects = sample['grouped_fig_layout_ids'], sample['grouped_fig_rrects']
        w, h = pil_img.size
        for gfig_layout_ids, gfig_rrect in zip(grouped_fig_layout_ids, grouped_fig_rrects):
            # print('g', gfig_rrect)
            gfig_rect = copy.deepcopy(gfig_rrect)
            gfig_rect = [gfig_rect[0] * w,  gfig_rect[1] * h,  gfig_rect[2] * w,  gfig_rect[3] * h]
            gfig = pil_img.crop(gfig_rect)
            # 🚀 修改点: 使用 safe_save 保存 gfig
            safe_save(gfig, os.path.join(OUTPUT_GFIG_TRAIN_DIR, pkg_type), f'{pdf_prefix}_{pmd_basename[:-3]}_{str(gfig_layout_ids)}.jpg')
            # gfig.save(os.path.join(OUTPUT_GFIG_TRAIN_DIR, pkg_type, f'{pdf_prefix}_{pmd_basename[:-3]}_{str(gfig_layout_ids)}.jpg'))      
        train_pkg_type_counts[pkg_type] = train_pkg_type_counts.get(pkg_type, 0) + 1

    print("  训练集标签分布 (页面数):")
    for pkg_type, count in sorted(train_pkg_type_counts.items()):
        print(f"    {pkg_type}: {count}")

    # --- 步骤 7: 生成 Llama-Factory 验证集 ---
    print("--- 正在处理验证集 ---")
    val_pkg_type_counts = {}
    
    for sample in tqdm(val_samples, desc=f"拷贝验证集图片至{OUTPUT_IMG_TXT_VAL_DIR}", unit="page"):
        # if sample['abandon_score'] > 0.1:
        #     continue
        pdf_prefix = os.path.basename(sample['res_dir'])[:-4]
        pmd_basename = os.path.basename(sample['pmd_name'])
        layout_basename = pmd_basename.replace('.md', '.json')
        i_page = int(pmd_basename.split('.')[0]) - 1
        pkg_type = sample['pkg_type']
        with fitz.open(sample['doc_name']) as doc:
            page_id, pil_img, img = page_loading(doc, i_page)
        # 🚀 修改点: 验证集 - 页面主图
        safe_save(pil_img, os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type), f'{pdf_prefix}_{pmd_basename[:-3]}.jpg')
        # 🚀 修改点: 验证集 - md
        safe_save(sample['pmd_name'], os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type), f'{pdf_prefix}_{pmd_basename}')
        # 🚀 修改点: 验证集 - json
        safe_save(sample['pmd_name'].replace('.md', '.json'), os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type), f'{pdf_prefix}_{layout_basename}')  
        # 🚀 修改点: 验证集 - pfig
        for pfig_name in sample['pfig_names']:
            pfig_basename = os.path.basename(pfig_name)
            safe_save(pfig_name, os.path.join(OUTPUT_FIG_VAL_DIR, pkg_type), f'{pdf_prefix}_{pfig_basename}')
        # pil_img.save(os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type, f'{pdf_prefix}_{pmd_basename[:-3]}.jpg'))
        # shutil.copy(sample['pmd_name'], os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type, f'{pdf_prefix}_{pmd_basename}'))
        # shutil.copy(sample['pmd_name'].replace('.md', '.json'), os.path.join(OUTPUT_IMG_TXT_VAL_DIR, pkg_type, f'{pdf_prefix}_{layout_basename}'))
        # for pfig_name in sample['pfig_names']:
        #     pfig_basename = os.path.basename(pfig_name)
        #     shutil.copy(pfig_name, os.path.join(OUTPUT_FIG_VAL_DIR, pkg_type, f'{pdf_prefix}_{pfig_basename}'))
        grouped_fig_layout_ids, grouped_fig_rrects = sample['grouped_fig_layout_ids'], sample['grouped_fig_rrects']
        w, h = pil_img.size
        for gfig_layout_ids, gfig_rrect in zip(grouped_fig_layout_ids, grouped_fig_rrects):
            # print('g', gfig_rrect)
            gfig_rect = copy.deepcopy(gfig_rrect)
            gfig_rect = [gfig_rect[0] * w,  gfig_rect[1] * h,  gfig_rect[2] * w,  gfig_rect[3] * h]
            gfig = pil_img.crop(gfig_rect)
            # 🚀 修改点: 使用 safe_save 保存 gfig
            safe_save(gfig, os.path.join(OUTPUT_GFIG_VAL_DIR, pkg_type), f'{pdf_prefix}_{pmd_basename[:-3]}_{str(gfig_layout_ids)}.jpg')
            # gfig.save(os.path.join(OUTPUT_GFIG_VAL_DIR, pkg_type, f'{pdf_prefix}_{pmd_basename[:-3]}_{str(gfig_layout_ids)}.jpg'))      
        val_pkg_type_counts[pkg_type] = val_pkg_type_counts.get(pkg_type, 0) + 1
    
    print("  验证集标签分布 (页面数):")
    for pkg_type, count in sorted(val_pkg_type_counts.items()):
        print(f"    {pkg_type}: {count}")
        
    print("--- 全部完成 ---")


if __name__ == "__main__":
    main()
