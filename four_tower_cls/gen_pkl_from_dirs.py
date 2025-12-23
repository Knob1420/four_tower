
'''
Author: 赵芷玲 zhaozhiling@cae.zhejianglab.com
Date: 2025-12-01 10:13:26
LastEditors: 赵芷玲 zhaozhiling@cae.zhejianglab.com
LastEditTime: 2025-12-01 13:57:28
FilePath: \云尖器件\gen_cleaned_img_txt_fig_cls.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
'''
import os
import glob
import json,shutil
from tqdm import tqdm
import joblib

INPUT_DIR = '/mnt/data1/dy/OCR/yj/labels/img_txt_fig_cls_1128'
PKG_TYPES = ['OQFN']
fig_cls_dir = os.path.join(INPUT_DIR, "fig_cls")
gfig_cls_dir = os.path.join(INPUT_DIR, "gfig_cls")
img_txt_cls_dir = os.path.join(INPUT_DIR, "img_txt_cls")
output_train_pkl = os.path.join(INPUT_DIR, f"train_data_{'_'.join(PKG_TYPES)}_relation.pkl")
output_val_pkl = os.path.join(INPUT_DIR, f"val_data_{'_'.join(PKG_TYPES)}_relation.pkl")


def main(): 
    # gfigs_train_dirs= [name for name in glob.glob(os.path.join(INPUT_DIR, "train",'*')) if os.path.isdir(name) and os.path.basename(name.replace("_cleaned", '')) in PKG_TYPES]
    gfigs_train_dirs = []
    gfigs_val_dirs = []
    train_relation = {}
    val_relation = {}
    for pkg_type in PKG_TYPES:
        if os.path.exists(os.path.join(gfig_cls_dir, "train", pkg_type)):
            gfigs_train_dirs.append(os.path.join(gfig_cls_dir, "train", pkg_type))
            train_relation[pkg_type] = []
        else:
            print(f"[Warning] 未在 'train' {os.path.join(gfig_cls_dir, 'train', pkg_type)}中找到 {pkg_type} 的gfigs目录")
        if os.path.exists(os.path.join(gfig_cls_dir, "val", pkg_type)):
            gfigs_val_dirs.append(os.path.join(gfig_cls_dir, "val", pkg_type))
            val_relation[pkg_type] = []
        else:
            print(f"[Warning] 未在 'val' 中找到 {pkg_type} 的gfigs目录")
    train_gfigs_info =[]
    for gfigs_train_dir in gfigs_train_dirs:
        gfigs_imgs = [name for name in glob.glob(os.path.join(gfigs_train_dir, '*.jpg'))]
        for gfigs_img in tqdm(gfigs_imgs, desc=f"Processing {os.path.basename(gfigs_train_dir)}"):
            gfigs_img_name = ".".join(os.path.basename(gfigs_img).split('.')[:-1])
            pdf_prefix = "_".join(gfigs_img_name.split('_')[:-2])
            page_id = gfigs_img_name.split('_')[-2]
            pkg_type = os.path.basename(gfigs_train_dir)
            prefix_name = pdf_prefix + "_" + page_id
            train_gfigs_info.append((pkg_type,prefix_name))
    train_gfigs_info_set = set(train_gfigs_info)
    val_gfigs_info =[]
    for gfigs_val_dir in gfigs_val_dirs:
        gfigs_imgs = [name for name in glob.glob(os.path.join(gfigs_val_dir, '*.jpg'))]
        for gfigs_img in tqdm(gfigs_imgs, desc=f"Processing {os.path.basename(gfigs_val_dir)}"):
            gfigs_img_name = ".".join(os.path.basename(gfigs_img).split('.')[:-1])
            pdf_prefix = "_".join(gfigs_img_name.split('_')[:-2])
            page_id = gfigs_img_name.split('_')[-2]
            pkg_type = os.path.basename(gfigs_val_dir)
            prefix_name = pdf_prefix + "_" + page_id
            val_gfigs_info.append((pkg_type,prefix_name))
    val_gfigs_info_set = set(val_gfigs_info)

    # for train_gfig_info in train_gfigs_info_set:
    for train_gfig_info in tqdm(train_gfigs_info_set, desc=f"Processing train_gfigs_info_set"):
        pkg_type,prefix_name = train_gfig_info
        curr_fig_cls_dir = os.path.join(fig_cls_dir, "train",pkg_type)
        fig_cls_imgs = [name for name in glob.glob(os.path.join(curr_fig_cls_dir, '*.jpg')) if prefix_name in os.path.basename(name)]
        if len(fig_cls_imgs) == 0:
            print(f"未找到{prefix_name}对应的fig_cls_img")
            continue
        curr_gfig_cls_dir = os.path.join(gfig_cls_dir, "train",pkg_type)
        gfig_cls_imgs = [name for name in glob.glob(os.path.join(curr_gfig_cls_dir, '*.jpg')) if prefix_name in os.path.basename(name)]
        if len(gfig_cls_imgs) == 0:
            print(f"未找到{prefix_name}对应的gfig_cls_img")
            continue
        curr_img_txt_cls_dir = os.path.join(img_txt_cls_dir, "train",pkg_type)
        img_txt_cls_imgs = [name for name in glob.glob(os.path.join(curr_img_txt_cls_dir, '*.jpg')) if prefix_name in os.path.basename(name)]
        if len(img_txt_cls_imgs) == 0:
            print(f"未找到{prefix_name}对应的img_txt_cls_img")
            continue
        train_relation[pkg_type].append({"gfig_imgs":gfig_cls_imgs,"fig_imgs":fig_cls_imgs,"layout_img":os.path.join(img_txt_cls_dir, "train",pkg_type,os.path.basename(img_txt_cls_imgs[0])),"json":os.path.join(img_txt_cls_dir, "train",pkg_type,os.path.basename(img_txt_cls_imgs[0]).replace(".jpg",".json"))})
    joblib.dump(train_relation, output_train_pkl, compress=3) 
    # for val_gfig_info in val_gfigs_info_set:
    for val_gfig_info in tqdm(val_gfigs_info_set, desc=f"Processing val_gfigs_info_set"):
        pkg_type,prefix_name = val_gfig_info
        curr_fig_cls_dir = os.path.join(fig_cls_dir, "val",pkg_type)
        fig_cls_imgs = [name for name in glob.glob(os.path.join(curr_fig_cls_dir, '*.jpg')) if prefix_name in os.path.basename(name)]
        if len(fig_cls_imgs) == 0:
            print(f"未找到{prefix_name}对应的fig_cls_img")
            continue
        curr_gfig_cls_dir = os.path.join(gfig_cls_dir, "val",pkg_type)
        gfig_cls_imgs = [name for name in glob.glob(os.path.join(curr_gfig_cls_dir, '*.jpg')) if prefix_name in os.path.basename(name)]
        if len(gfig_cls_imgs) == 0:
            print(f"未找到{prefix_name}对应的gfig_cls_img")
            continue
        curr_img_txt_cls_dir = os.path.join(img_txt_cls_dir, "val",pkg_type)
        img_txt_cls_imgs = [name for name in glob.glob(os.path.join(curr_img_txt_cls_dir, '*.jpg')) if prefix_name in os.path.basename(name)]
        if len(img_txt_cls_imgs) == 0:
            print(f"未找到{prefix_name}对应的img_txt_cls_img")
            continue

        val_relation[pkg_type].append({"gfig_imgs":gfig_cls_imgs,"fig_imgs":fig_cls_imgs,"layout_img":os.path.join(img_txt_cls_dir, "val",pkg_type,os.path.basename(img_txt_cls_imgs[0])),"json":os.path.join(img_txt_cls_dir, "val",pkg_type,os.path.basename(img_txt_cls_imgs[0]).replace(".jpg",".json"))})
    joblib.dump(val_relation, output_val_pkl, compress=3) 

main()
