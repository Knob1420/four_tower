# -*- coding: utf-8 -*-
"""
Created on Thu Dec  4 22:44:34 2025

@author: ZJ
"""

import torch
import pandas as pd
import numpy as np
import json, io
from torch.utils.data import Dataset
from transformers import TapasConfig, TapasTokenizer, Trainer, TrainingArguments
import pandas as pd
import glob, json, os
from transformers import TapasModel, TapasPreTrainedModel
from transformers.modeling_outputs import TokenClassifierOutput
import torch.nn as nn
import warnings
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import openpyxl
import pandas as pd
import numpy as np


warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", message="Was asked to gather along dimension 0, but all input tensors were scalars")


class TableDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_len=512):
        """
        data_list: list of dict, 每个元素包含:
          - 'table_df': pandas DataFrame (原始表格)
          - 'labels': dict, {(r, c): "HEADER_PARAM"} (你的标注数据)
        """
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        table = item['table_df']
        table = table.fillna("")
        table = table.astype(str)
        # pd.read_html(header=None) 会产生 Int64Index (0, 1, 2...)
        # TAPAS Tokenizer 期望列名是字符串
        table.columns = table.columns.astype(str)
        
        # 将 JSON 的 list 转换为 {(r,c): label} 方便查询
        label_map = item['labels'] 
        
        encoding = self.tokenizer(
            table=table,
            queries="Extract table structure",
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        
        # 移除 batch 维度 (1, seq_len) -> (seq_len)
        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()
        # TAPAS 的 token_type_ids 包含 [segment_ids, col_ids, row_ids, ...]
        token_type_ids = encoding["token_type_ids"].squeeze()

        # 2. 构建 Labels 序列
        # 初始化为 -100 (PyTorch CrossEntropyLoss 默认忽略 -100)
        labels = torch.full((self.max_len,), -100, dtype=torch.long)
        
        # 获取 Row IDs 和 Col IDs (TAPAS base模型通常 index 2是row, 1是col，视具体配置而定)
        # 官方 google/tapas-base-finetuned-wtq 配置:
        # vocab_size, segment_vocab_size, column_vocab_size, row_vocab_size...
        # token_type_ids shape: [7, seq_len]
        # index 0: segment_ids
        # index 1: column_ids
        # index 2: row_ids
        row_ids = token_type_ids[:, 2]
        col_ids = token_type_ids[:, 1]
        
        # 验证一下 shape (调试用，确保它是 seq_len)
        # print(row_ids.shape)
        
        # 遍历所有 token
        seq_len = input_ids.size(0)
        for i in range(seq_len):
            if attention_mask[i] == 0:
                continue # Skip padding
                
            # 获取当前 token 在表格中的坐标
            r = row_ids[i].item()
            c = col_ids[i].item()
            
            # r=0, c=0 在 TAPAS 内部通常代表特殊 token ([CLS] 等)，或者 coordinates 从 1 开始
            # huggingface 的 implementation 中，r=0, c=0 通常是 padding 或 special tokens
            # 真实数据的 row_index 从 0 开始，但在 id 中可能偏移
            # 我们需要检查 tokenizer.config.max_num_rows 等细节
            # 通常：如果 r=0 或 c=0，说明它是 Special Token，不是具体单元格
            
            if r > 0 and c > 0:
                # 还原为 DataFrame 的索引 (通常减 1)
                real_r = r - 1
                real_c = c - 1
                
                # 在标注 Map 中查找
                if (real_r, real_c) in label_map:
                    label_str = label_map[(real_r, real_c)]
                    # labels[i] = label2id.get(label_str, label2id["O"])
                    labels[i] = label2id.get(label_str, label2id["DEFAULT"])
                else:
                    labels[i] = label2id["DEFAULT"] # 或者 "O"
            
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": labels
        }
    

class TapasForCellClassification(TapasPreTrainedModel):
    def __init__(self, config, num_labels=None, **kwargs):
        super().__init__(config)
        # 允许在 from_pretrained 里通过 num_labels 覆盖配置，避免意外的 TypeError

        self.num_labels = config.num_labels
        
        # 加载 TAPAS 基础模型
        self.tapas = TapasModel(config)
        
        # 定义 dropout
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # 定义分类层 (Hidden Size -> Num Labels)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        # 初始化权重
        self.init_weights()

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        outputs = self.tapas(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # 获取序列输出 (Batch, Seq_Len, Hidden)
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        
        # 预测 logits (Batch, Seq_Len, Num_Labels)
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            # Flatten 计算 loss
            # View: (Batch * Seq_Len, Num_Labels)
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits = logits.view(-1, self.num_labels)
                active_labels = labels.view(-1)
                
                # 只计算非 Padding 且非 Ignore (-100) 的 loss
                # 这里简单起见直接利用 CrossEntropyLoss 的 ignore_index=-100 特性
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        # return {'locigs': logits, 'loss': loss}
        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    
    
def compute_metrics(eval_pred):
    """
    计算 Token 级别的 Accuracy
    需要过滤掉 label_ids 为 -100 的 padding 部分
    """
    predictions, labels = eval_pred
    # predictions 是 logits (Batch, Seq, NumLabels)，取最大值索引
    preds = np.argmax(predictions, axis=2)

    # 展平列表，只保留真实标签不是 -100 的部分
    true_predictions = [
        p for prediction, label in zip(preds, labels) 
        for (p, l) in zip(prediction, label) if l != -100
    ]
    
    true_labels = [
        l for prediction, label in zip(preds, labels) 
        for (p, l) in zip(prediction, label) if l != -100
    ]

    # 计算整体准确率
    acc = accuracy_score(true_labels, true_predictions)
    
    target_names = [id2label[i] for i in sorted(list(set(true_labels)))]
    print("\n" + classification_report(true_labels, true_predictions, target_names=target_names))
    
    return {
        "accuracy": acc,
    }


# ==========================================
# Excel 数据加载与转换函数
# ==========================================

def get_hex_from_cell(cell):
    """
    从单元格获取不带 Alpha 通道的 Hex 颜色代码
    """
    if not cell.fill or not cell.fill.start_color:
        return None
    
    color_obj = cell.fill.start_color
    
    # 只处理 RGB 类型的颜色
    if color_obj.type == 'rgb':
        hex_code = color_obj.rgb # 通常返回 'FFFF9999' (aRGB)
        if hex_code:
            # 如果长度是 8 (包含透明度)，切掉前两位; 如果是 6，直接用
            clean_hex = hex_code[2:] if len(hex_code) == 8 else hex_code
            return clean_hex.upper()
            
    return None

def load_data_from_excel(excel_path, max_rows=8500):
    """
    读取人工修正后的 Excel，生成 TAPAS 训练数据格式。
    
    Args:
        excel_path: Excel 文件路径
        max_rows: 只读取前 max_rows 行 (用户指定 8500)
    
    Returns:
        data_list: [{'table_df': df, 'labels': {(r,c): 'LABEL'}}, ...]
    """
    print(f"正在从 Excel 加载数据: {excel_path} (仅限前 {max_rows} 行)...")
    
    # 1. 定义颜色到标签的映射
    HEX_TO_LABEL = {
        "FFCC99": "HEADER_PARAM",  # 对应 symbol (橙色)
        "FF9999": "HEADER_MODEL",  # 对应 model (红色)
        "FFFF99": "HEADER_RANGE",  # 对应 range (黄色)
        "99CCFF": "HEADER_UNIT",   # 对应 unit (蓝色)
    }

    wb = openpyxl.load_workbook(excel_path, data_only=True)
    sheet = wb.active
    
    data_list = []
    
    # 临时存储当前表格的数据
    current_text_rows = []
    current_label_map = {} # 格式 {(r, c): "LABEL"}
    
    # 使用 islice 或者 enumerate 控制行数
    rows_iter = list(sheet.iter_rows(max_row=max_rows))
    
    # 状态标记
    is_reading_data = False
    
    for row_idx, row in enumerate(rows_iter):
        first_val = str(row[0].value) if row[0].value else ""
        
        # --- A. 检测新表格开始 (根据文件名行) ---
        if ".html" in first_val:
            # 保存上一个表格
            if current_text_rows:
                df = pd.DataFrame(current_text_rows, dtype=str).fillna("")
                if not df.empty:
                    df = df.loc[:, (df != "").any(axis=0)]
                    data_list.append({"table_df": df, "labels": current_label_map})
            
            # 重置
            current_text_rows = []
            current_label_map = {}
            is_reading_data = False
            continue
            
        # --- B. 跳过图例行 ---
        if "配色图例" in first_val:
            is_reading_data = True # 图例之后通常紧跟数据
            continue
            
        # --- C. 读取数据行 ---
        is_empty_row = all(c.value is None for c in row)
        
        if is_reading_data and not is_empty_row:
            row_text = []
            row_idx_in_table = len(current_text_rows) # 当前行在当前表格中的相对索引 (0, 1, 2...)
            
            has_content = False
            for col_idx, cell in enumerate(row):
                # 1. 获取文本
                val = str(cell.value) if cell.value is not None else ""
                row_text.append(val)
                if val: has_content = True
                
                # 2. 获取颜色并映射
                hex_color = get_hex_from_cell(cell)
                
                if hex_color in HEX_TO_LABEL:
                    label_name = HEX_TO_LABEL[hex_color]
                    # 记录坐标 (row, col) -> Label
                    # 对应 TableDataset 中的 label_map[(real_r, real_c)]
                    current_label_map[(row_idx_in_table, col_idx)] = label_name
            
            # 只有当这一行不仅仅是 Excel 的空行时才添加
            if has_content:
                current_text_rows.append(row_text)

    # --- D. 循环结束，保存最后一个表格 ---
    if current_text_rows:
        df = pd.DataFrame(current_text_rows, dtype=str).fillna("")
        if not df.empty:
            df = df.loc[:, (df != "").any(axis=0)]
            data_list.append({"table_df": df, "labels": current_label_map})
            
    return data_list

# ==========================================
# 数据过滤与增强函数
# ==========================================

def filter_invalid_samples(data_list):
    """
    过滤掉没有任何有效标签的样本（即只有 DEFAULT 的表格）。
    """
    filtered_list = []
    dropped_count = 0
    
    for item in data_list:
        # 如果 labels 字典不为空，说明包含至少一个关键标注
        if item['labels'] and len(item['labels']) > 0:
            filtered_list.append(item)
        else:
            dropped_count += 1
            
    print(f"数据过滤完成: 保留 {len(filtered_list)} 个, 丢弃 {dropped_count} 个无标签样本。")
    return filtered_list

def augment_data(data_list):
    """
    对数据进行增强。
    目前策略：表格转置 (Transpose)。
    """
    print("正在进行数据增强 (转置)...")
    augmented_list = []
    
    for item in data_list:
        df = item['table_df']
        labels = item['labels']
        
        # 1. 添加原始数据
        augmented_list.append(item)
        
        # 2. 生成转置数据
        try:
            # DataFrame 转置
            df_T = df.T
            
            # 重置索引和列名，确保是默认的整数索引
            df_T = df_T.reset_index(drop=True)
            df_T.columns = range(df_T.shape[1])
            
            # 标签坐标转置: (row, col) -> (col, row)
            labels_T = {}
            for (r, c), label_val in labels.items():
                labels_T[(c, r)] = label_val
            
            augmented_list.append({
                'table_df': df_T,
                'labels': labels_T
            })
        except Exception as e:
            print(f"Warning: Transpose failed for a table. Skipping augmentation for this item. Error: {e}")
            continue
            
    print(f"增强完成: 样本数从 {len(data_list)} 增加到 {len(augmented_list)}")
    return augmented_list

# ==========================================
# 主程序入口修改
# ==========================================

if __name__ == "__main__":
    # 标签定义
    label_list = [
        "DEFAULT" ,
        "HEADER_PARAM", 
        "HEADER_MODEL", 
        "HEADER_RANGE", 
        "HEADER_UNIT",
    ]

    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for i, label in enumerate(label_list)}
    
    MODEL_NAME = "google/tapas-base"
    tokenizer = TapasTokenizer.from_pretrained(MODEL_NAME)
    config = TapasConfig.from_pretrained(MODEL_NAME, num_labels=len(label_list))

    EXCEL_PATH = "labels/tapas_QFP_SC_1127/annotated_pkg_tables_fixed_8500_compressed.xlsx" 
    
    # 1. 加载原始数据
    raw_data = load_data_from_excel(EXCEL_PATH, max_rows=8500)
    
    if len(raw_data) == 0:
        print("Error: No data found.")
    else:        
        # 2. 过滤无标签数据 (必须在拆分前做，保证训练集和验证集都有效)
        clean_data = filter_invalid_samples(raw_data)
        
        if len(clean_data) == 0:
            print("Error: All data was filtered out (no labels found).")
            exit()

        # 3. 拆分训练集和验证集
        train_data_raw, val_data = train_test_split(clean_data, test_size=0.2, random_state=42)
        
        # 4. 对训练集进行增强
        train_data = augment_data(train_data_raw)

        print(f"Training tables (Final): {len(train_data)}")
        print(f"Validation tables (Final): {len(val_data)}")

        # 构建 Dataset
        train_dataset = TableDataset(train_data, tokenizer)
        eval_dataset = TableDataset(val_data, tokenizer)

        # 实例化模型
        model = TapasForCellClassification.from_pretrained(MODEL_NAME, config=config)

        # 训练参数
        training_args = TrainingArguments(
            output_dir="./tapas_package_parser",
            num_train_epochs=10, # 增强后数据量翻倍，可视情况稍微减少 epoch 或保持不变
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            logging_steps=10,
            learning_rate=5e-5,
            remove_unused_columns=False
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics
        )

        print("Starting training...")
        trainer.train()

        print("Saving final model...")
        model.save_pretrained("./tapas_package_parser_final")
        tokenizer.save_pretrained("./tapas_package_parser_final")
        print("Done!")
