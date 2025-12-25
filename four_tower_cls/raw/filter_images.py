'''
Author: 赵芷玲 zhaozhiling@cae.zhejianglab.com
Date: 2025-10-17 17:18:07
LastEditors: 赵芷玲 zhaozhiling@cae.zhejianglab.com
LastEditTime: 2025-12-11 13:54:03
FilePath: \SOP\filter_images.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 16:54:04 2025

@author: HP
"""

import os,shutil,glob
from PIL import Image
import imagehash
from collections import defaultdict

def find_and_remove_duplicate_images(folder_path, output_dir, hash_function=imagehash.phash, similarity_threshold=3):
    """
    查找并删除文件夹中的重复图片
    
    参数:
        folder_path: 图片文件夹路径
        hash_function: 哈希算法，默认为感知哈希(phash)
        similarity_threshold: 哈希值差异阈值，小于此值视为重复图片
    """
    if not os.path.exists(folder_path):
        print(f"错误：文件夹 '{folder_path}' 不存在")
        return
    os.makedirs(output_dir, exist_ok=True)
    # 存储哈希值与对应文件路径的映射
    hash_dict = defaultdict(list)
    removed_count = 0
    processed_count = 0
    
    # 支持的图片格式
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp', '.tiff')
    
    print("开始扫描图片...")
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    

    filenames = [f for f in glob.glob(os.path.join(folder_path, "**", "*"),recursive=True)
               if f.lower().endswith(image_extensions)]
    print(f"共发现 {len(filenames)} 张图片")
    # 遍历文件夹中的所有文件
    # for filename in os.listdir(folder_path):
    #     file_path = os.path.join(folder_path, filename)
    for file_path in filenames:
        # 检查是否为图片文件
        # if not filename.lower().endswith(image_extensions):
        #     continue
            
        if not os.path.isfile(file_path):
            continue
            
        try:
            # 打开图片并计算哈希值
            with Image.open(file_path) as img:
                image_hash = imagehash.phash(img)
            
            processed_count += 1
            print(f"已处理: {file_path}")
            
            # 检查是否与已有图片相似
            is_duplicate = False
            for existing_hash in hash_dict.keys():
                if image_hash - existing_hash <= similarity_threshold:
                    # 发现重复图片，删除当前文件
                    # os.remove(file_path)
                    # print(f"删除重复图片: {filename} (与 {os.path.basename(hash_dict[existing_hash][0])} 相似)")
                    shutil.move(file_path, output_dir)
                    print(f"复制重复图片: {file_path} (与 {os.path.basename(hash_dict[existing_hash][0])} 相似)")
                    with open(os.path.join(output_dir, "duplicate.txt"), 'a') as f:
                        f.write(f"{file_path};{os.path.basename(hash_dict[existing_hash][0])}\n")
                    removed_count += 1
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                # 如果不是重复图片，添加到字典中
                hash_dict[image_hash].append(file_path)
                
        except Exception as e:
            # print(f"处理图片 {filename} 时出错: {e}")
            print(f"处理图片 {file_path} 时出错: {e}")
            continue
    
    print(f"\n去重完成！")
    print(f"共处理图片: {processed_count} 张")
    print(f"删除重复图片: {removed_count} 张")
    print(f"保留唯一图片: {processed_count - removed_count} 张")

# 使用示例
if __name__ == "__main__":
    # 替换为你的图片文件夹路径
    image_folder = "D:/云尖器件/SR/best_model_gfig_table_layout_QFP_SC_NPKG_20251209_1556_f1_0.9882_TSR_0.4_inference_right_case"
    output_dir = "D:/云尖器件/SR/best_model_gfig_table_layout_QFP_SC_NPKG_20251209_1556_f1_0.9882_TSR_0.4_inference_right_case重复-阈值5"
    find_and_remove_duplicate_images(image_folder,output_dir,similarity_threshold=5)
