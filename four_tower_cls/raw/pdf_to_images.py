'''
Author: 赵芷玲 zhaozhiling@cae.zhejianglab.com
Date: 2025-10-17 12:51:03
LastEditors: 赵芷玲 zhaozhiling@cae.zhejianglab.com
LastEditTime: 2025-10-22 09:38:40
FilePath: \SOP\detect_figure.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 15 16:23:45 2025

@author: HP
"""
import os,glob,shutil
static_dir = "static/"
if not os.path.exists(static_dir):
    os.makedirs(static_dir)
import numpy as np
import re
import fitz
print("fitz 模块路径：", fitz.__file__)
print("fitz 版本：", getattr(fitz, '__version__', '无版本信息'))
from PIL import Image
import logging
import traceback
from pathlib import Path
# 创建logger
logger = logging.getLogger('my_app')
logger.setLevel(logging.DEBUG)

# 避免重复记录
if not logger.handlers:
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 创建文件处理器
    file_handler = logging.FileHandler('predict_and_find_figures.log')
    file_handler.setLevel(logging.DEBUG)
    
    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    # 添加处理器到logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
passwords = ["docs061384"]

def pdf_to_images(pdf_path,output_dir, img_max_side_len=6000):
    doc = fitz.open(pdf_path)
    os.makedirs(output_dir,exist_ok=True)
    if doc.is_encrypted:
        # 如果文档加密，尝试使用密码
        # 合并多个条件：文件名不含“密码” 或 正则未匹配到 或 密码验证失败
        if ("密码" in os.path.basename(pdf_path) and 
            (match := re.compile(r"密码\s*([\w-]+)").search(os.path.basename(pdf_path))) and 
             doc.authenticate((curr_password := match.group(1)))):
            passwords.append(curr_password)
            print("密码验证成功")
        else:
            for password in passwords:
                if doc.authenticate(password):
                    print("密码验证成功")
                    break
    for i_page in range(len(doc)):
        page = doc.load_page(i_page)
        orig_size = page.rect.width, page.rect.height           
        ratio = img_max_side_len / max(orig_size) 
        pix = page.get_pixmap(matrix=fitz.Matrix(ratio, ratio)) 
        pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        output_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_path = os.path.join(output_dir,f"{output_name}_{i_page + 1}.jpg")
        # 保存图像
        pil_img.save(output_path)
        logger.info(f"成功转化：{output_path}")
    # logger.info(f"成功转化：{pdf_path}")

if __name__ == "__main__":
    input_pdf = '/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/train/data/内部_SOP_去重'
    output_root_dir = "/home/zjlab/Documents/build_LLMs/NLP_course_hf/zj-yj/train/data/output/SOP"
    pdf_paths = [os.path.abspath(name) for name in sorted(glob.glob(os.path.join(input_pdf, '**/*'), recursive=True)) if name.lower().endswith(('.pdf', '.xps'))]
    for pdf_path in pdf_paths:
        relative_dir = os.path.relpath(os.path.dirname(pdf_path),os.path.abspath(input_pdf))
        try:
            pdf_to_images(pdf_path, os.path.join(output_root_dir,relative_dir))
        except:
            logger.error(f"转换图片失败,{traceback.format_exc()}")
            