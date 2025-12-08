# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 16:01:13 2025

@author: ZJ
"""

import torch
import pandas as pd
import numpy as np
import glob
import os
import io
from tqdm import tqdm
from transformers import TapasConfig, TapasTokenizer, TapasModel, TapasPreTrainedModel
import torch.nn as nn
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment
from collections import Counter
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", message="Was asked to gather along dimension 0, but all input tensors were scalars")



# ==========================================
# 1. 模型类定义
# ==========================================
class TapasForCellClassification(TapasPreTrainedModel):
    def __init__(self, config, num_labels=None, **kwargs):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.tapas = TapasModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.init_weights()

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        outputs = self.tapas(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)
        return logits

# ==========================================
# 2. 配置与颜色映射
# ==========================================
LABEL_LIST = ["HEADER_PARAM", "HEADER_MODEL", "HEADER_RANGE", "HEADER_UNIT", "DEFAULT"] 
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

# 颜色映射 (Hex, 无 # 号)
# HEADER_PARAM -> symbol -> 橙色 (FFCC99)
# HEADER_MODEL -> model -> 红色 (FF9999)
COLOR_MAP = {
    "HEADER_PARAM": "FFCC99",
    "HEADER_MODEL": "FF9999",
    "HEADER_RANGE": "FFFF99",  # 对应 range (黄色)
    "HEADER_UNIT": "99CCFF",   # 对应 unit (蓝色)
    "DEFAULT": None # 无填充
}

# 图例展示名称
LEGEND_MAP = {
    "symbol": "FFCC99",
    "model": "FF9999",
    "range": "FFFF99",
    "unit": "99CCFF",
    "default": "FFFFFF",
}

def predict_single_table(model, tokenizer, df, device):
    """
    对单个 DataFrame 进行预测，返回一个与 df 形状相同的 label 矩阵
    """
    # 1. 预处理
    df = df.fillna("").astype(str)
    # TAPAS 需要列名为 str
    df.columns = df.columns.astype(str) 
    
    # 2. Tokenize
    inputs = tokenizer(
        table=df,
        queries="Extract table structure", # Dummy query
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )
    
    # 移至 GPU
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 3. 推理
    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            token_type_ids=inputs["token_type_ids"]
        )
        # 获取预测 ID
        preds = torch.argmax(logits, dim=2).squeeze().cpu().numpy() # shape: (seq_len,)
    
    # 4. 将 Token 级预测映射回 单元格 (Row, Col)
    token_type_ids = inputs["token_type_ids"].squeeze().cpu().numpy()
    row_ids = token_type_ids[:, 2] # 索引 2 是 row_id
    col_ids = token_type_ids[:, 1] # 索引 1 是 col_id
    
    # 初始化结果矩阵 (默认 DEFAULT)
    rows, cols = df.shape
    cell_predictions = [["DEFAULT" for _ in range(cols)] for _ in range(rows)]
    
    # 临时存储每个单元格收到的所有 token 投票
    cell_votes = {} # {(r, c): [label_id, label_id...]}
    
    seq_len = len(preds)
    for i in range(seq_len):
        # 0 表示 padding 或 special tokens
        if inputs["attention_mask"].squeeze()[i] == 0:
            continue
            
        r_id = row_ids[i]
        c_id = col_ids[i]
        
        # TAPAS 中，r_id=0 或 c_id=0 通常是表头之外的特殊token，或者是CLS
        # 具体取决于 tokenizer 配置，但通常有效数据从 1 开始
        if r_id > 0 and c_id > 0:
            real_r = r_id - 1
            real_c = c_id - 1
            
            # 防止越界 (如果 truncation 导致 row_ids 不对齐，通常不会，但为了安全)
            if real_r < rows and real_c < cols:
                if (real_r, real_c) not in cell_votes:
                    cell_votes[(real_r, real_c)] = []
                cell_votes[(real_r, real_c)].append(preds[i])

    # 5. 投票决定最终标签
    for (r, c), votes in cell_votes.items():
        # 取众数 (Most Common)
        most_common_id = Counter(votes).most_common(1)[0][0]
        label_str = ID2LABEL[most_common_id]
        cell_predictions[r][c] = label_str
        
    return cell_predictions

def save_to_excel(results, output_path):
    """
    将结果列表写入 Excel，应用格式
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Predicted Tables"
    
    current_row = 1
    
    for item in tqdm(results, desc="Writing to Excel"):
        filename = item['file']
        df = item['df']
        pred_grid = item['labels']
        
        # 1. 写入文件名
        ws.cell(row=current_row, column=1, value=filename)
        ws.cell(row=current_row, column=1).font = Font(bold=True, size=12)
        current_row += 1
        
        # 2. 写入图例 (每个表格上方都写一遍，或者只在最上方写一遍，这里复刻原逻辑)
        ws.cell(row=current_row, column=1, value="预测图例:")
        col_offset = 2
        for name, color in LEGEND_MAP.items():
            cell = ws.cell(row=current_row, column=col_offset, value=name)
            if color != "FFFFFF":
                cell.fill = PatternFill(start_color=color, end_color=color, fill_type="solid")
            cell.alignment = Alignment(horizontal='center')
            col_offset += 1
        current_row += 2
        
        # 3. 写入表格内容并上色
        data_values = df.values.tolist()
        start_row_idx = current_row
        
        for r_idx, row_data in enumerate(data_values):
            for c_idx, cell_value in enumerate(row_data):
                # 写入值
                excel_cell = ws.cell(row=start_row_idx + r_idx, column=c_idx + 1, value=str(cell_value))
                
                # 获取预测标签 -> 颜色
                label_str = pred_grid[r_idx][c_idx]
                hex_color = COLOR_MAP.get(label_str)
                
                # 上色
                if hex_color:
                    excel_cell.fill = PatternFill(start_color=hex_color, end_color=hex_color, fill_type="solid")
        
        current_row += len(data_values) + 2 # 空两行
        
    wb.save(output_path)
    print(f"处理完成！文件已保存至: {output_path}")

def main():
    # --- 配置路径 ---
    MODEL_PATH = "./tapas_package_parser_final"  # 训练好模型的保存路径
    HTML_DIR = 'labels/tapas_QFN_1127/pkg' #"labels/tapas_QFP_SC_1127/pkg" # 待预测的 HTML 文件夹
    OUTPUT_XLSX = "labels/tapas_QFN_1127/tapas_pred_QFN_1127.xlsx"
    
    # 检查设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 加载模型和 Tokenizer
    print("Loading model...")
    tokenizer = TapasTokenizer.from_pretrained(MODEL_PATH)
    config = TapasConfig.from_pretrained(MODEL_PATH)
    model = TapasForCellClassification.from_pretrained(MODEL_PATH, config=config)
    model.to(device)
    
    # 2. 获取文件列表
    # 假设递归查找所有 json 对应的 html，或者直接查找 html
    html_files = [name for name in glob.glob(os.path.join(HTML_DIR, "**", "*.html"), recursive=True) if 'compress' not in name]
    
    if not html_files:
        print(f"No HTML files found in {HTML_DIR}")
        return

    print(f"Found {len(html_files)} files. Starting inference...")
    
    results = []
    
    # 3. 循环推理
    for html_file in tqdm(html_files, desc="Inference"):
        try:
            with open(html_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 读取表格
            dfs = pd.read_html(io.StringIO(content), header=None)
            if not dfs: continue
            
            # 通常一个文件只有一个主表格，取第一个
            df = dfs[0]
            
            # 预测
            pred_labels = predict_single_table(model, tokenizer, df, device)
            
            results.append({
                "file": html_file,
                "df": df,
                "labels": pred_labels
            })
            
        except Exception as e:
            print(f"Error processing {html_file}: {e}")
            continue

    # 4. 保存结果
    save_to_excel(results, OUTPUT_XLSX)

if __name__ == "__main__":
    main()
