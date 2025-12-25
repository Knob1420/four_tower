import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import AutoModel, AutoImageProcessor, AutoTokenizer, TapasTokenizer
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
from pathlib import Path
from io import StringIO
import glob, os, json
import random
from torch.optim import AdamW
from PIL import Image
import joblib
import logging
import datetime
import sys
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse

#%%
class Config:
    # --- 运行模式 ---
    mode = "train"
    
    # --- 硬件与路径 ---
    num_workers = 4
    # pkl文件内容的格式是：{"QFP":[{{"gfig_imgs":小图连通图路径（list）,"fig_imgs":OCR-小图路径（list）,"layout_img":当前页面整图路径,"json":OCR-json路径},{}],"SC":[{},{}]...}
    train_pkl = '/mnt/data1/dy/OCR/yj/labels/img_txt_fig_cls_1128/train_QFP_QFN_SOP_SC_NPKG.pkl'
    val_pkl = '/mnt/data1/dy/OCR/yj/labels/img_txt_fig_cls_1128/val_QFP_QFN_SOP_SC_NPKG.pkl'
    train_pkg_type = ["QFP",'SC','NPKG','QFN','SOP']

    active_modalities = ['gfig','table','text','layout'] 

    output_base = "/mnt/data1/zzl/four_tower/"
    _modality_str = "_".join(active_modalities)
    output_dir = os.path.join(output_base, f"modality_{_modality_str}")

    # --- 模型与任务 ---
    vision_model_name = "google/vit-base-patch16-384"
    text_model_name = 'bert-base-uncased'
    table_model_name = 'google/tapas-base'
    num_labels = 2
    max_length = 512


    # --- 训练流程控制 ---
    epochs = 2                # 训练总轮数
    per_device_batch_size = 16           # 批次大小 (384模型显存占用大，显存小请调低)
    learning_rate = 2e-5      # 学习率
    
    # --- 验证与预测策略 ---
    val_step_interval = 10    # 每训练多少步(step)进行一次验证
    prediction_threshold = 0.4 # 【关键参数】正类(Class 1)的判定阈值。
                               # 如果 预测概率(Class 1) > 0.6，则判定为1，否则为0
                               # 默认通常是0.5，调高此值可提高精确率(Precision)，降低召回率(Recall)



    pkg_type_to_int = {
        'NPKG': 0, 'SC': 1, 'QFN': 1, 'QFP':1, 'SOP':1, 
        'SF':1, 'SD':1, 'BGA':1, 'DIP':1, 'PLCC':1, 'SR':1,'DFN':1,'SX':1,'SL':1
    }
    

# ==========================================
# 1. DDP 初始化辅助函数
# ==========================================
def setup_ddp():
    # 从环境变量获取 RANK 和 WORLD_SIZE (由 torchrun 自动设置)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        
        # 初始化进程组
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    else:
        # 回退到单卡模式 (方便调试)
        print("未检测到 DDP 环境，回退到单卡模式...")
        return 0, 0, 1

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()



# 用于多卡 Loss 汇聚打印
def reduce_mean(tensor, nprocs):
    if not dist.is_initialized():
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= nprocs
    return rt


def setup_logger(output_dir):
    """
    配置 logger: 同时输出到控制台和日志文件
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir,exist_ok=True)
    
    # 生成带时间戳的日志文件名
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(output_dir, f"training_log_{timestamp}.txt")

    logger = logging.getLogger("TrainLogger")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers(): logger.handlers.clear()
    
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    logger.addHandler(file_handler)
    
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(stream_handler)
    return logger

def log_config(logger, config_class):
    """
    反射打印 Config 类中的所有参数
    """
    logger.info("\n" + "="*30)
    logger.info("🛠️  TRAINING CONFIGURATION")
    logger.info("="*30)
    for key in dir(config_class):
        if not key.startswith("__"):
            value = getattr(config_class, key)
            logger.info(f"{key}: {value}")
    logger.info("="*30 + "\n")



# ==========================================
# 1. 辅助模块：Attention Pooling
# ==========================================
class AttentionAggregation(nn.Module):
    """
    用于将变长的特征序列 (例如 N 个插图特征) 聚合为一个固定向量。
    相比 MaxPooling，它可以自动学习哪些插图更重要。
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, features):
        # features shape: [N, hidden_dim] (N是该页面的插图数量)
        if features.size(0) == 0:
            return None # Should be handled by parent

        # 计算权重 weights: [N, 1]
        attn_weights = self.attention(features)
        attn_weights = torch.softmax(attn_weights, dim=0)

        # 加权求和: [1, hidden_dim]
        aggregated = torch.sum(features * attn_weights, dim=0, keepdim=True)
        return aggregated

# ==========================================
# 2. 核心模型：多模态二分类器
# ==========================================
class DatasheetClassifier(nn.Module):
    def __init__(self,active_modalities, num_labels=2,text_model_name='bert-base-uncased',
                 vision_model_name='google/vit-base-patch16-384',
                 table_model_name='google/tapas-base'):
        super().__init__()

        self.active_modalities = active_modalities
        self.modality_dropout_rate = 0.15
        self.total_dim = 0
        self.fig_encoder = None
        self.table_encoder = None
        self.layout_encoder = None
        self.text_encoder = None
        for modality in active_modalities:
            if modality == 'gfig':
                self.fig_encoder = AutoModel.from_pretrained(vision_model_name)
                self.fig_dim = self.fig_encoder.config.hidden_size # ViT hidden size
                self.fig_aggregator = AttentionAggregation(self.fig_dim)
                self.total_dim += self.fig_dim
                self.no_fig_embedding = nn.Parameter(torch.randn(1, self.fig_dim))
            elif modality == 'layout':
                self.layout_encoder = AutoModel.from_pretrained(vision_model_name)
                self.layout_dim = self.layout_encoder.config.hidden_size
                self.total_dim += self.layout_dim 
            elif modality == 'text':
                self.text_encoder = AutoModel.from_pretrained(text_model_name)
                self.text_dim = self.text_encoder.config.hidden_size
                self.total_dim += self.text_dim
                self.no_text_embedding = nn.Parameter(torch.randn(1, self.text_dim))
            elif modality == 'table':
                self.table_encoder = AutoModel.from_pretrained(table_model_name)
                self.table_dim = self.table_encoder.config.hidden_size
                self.table_aggregator = AttentionAggregation(self.table_dim)
                self.total_dim += self.table_dim
                self.no_table_embedding = nn.Parameter(torch.randn(1, self.table_dim))
            else:
                logger.warning(f"未找到{modality}encoder")

        # --- 分类器 ---
        logger.info(f"🔥 Active Modalities: {active_modalities} | Total Feature Dim: {self.total_dim}")
        
        self.classifier = nn.Sequential(
            nn.Linear(self.total_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_labels) # 二分类输出 logits
        )

    def _extract_text_feature(self, inputs):
        # inputs 是 tokenizer 的输出 (input_ids, attention_mask)
        outputs = self.text_encoder(**inputs)
        return outputs.last_hidden_state[:, 0, :] # 取 [CLS]

    def _extract_layout_feature(self, pixel_values):
        outputs = self.layout_encoder(pixel_values=pixel_values)
        return outputs.last_hidden_state[:, 0, :] # 取 [CLS]
    
    def _extract_fig_feature(self, pixel_values):
        outputs = self.fig_encoder(pixel_values=pixel_values)
        return outputs.last_hidden_state[:, 0, :] # 取 [CLS]

    def _extract_table_feature(self, inputs):
        # TAPAS outputs
        outputs = self.table_encoder(**inputs)
        return outputs.last_hidden_state[:, 0, :] # 取 [CLS]

    def forward(self, batch_data):
        """
        batch_data: 字典包含各个模态的输入
        modality_dropout: 训练时以一定概率随机丢弃某个模态(强制使用 no_embedding)，增强鲁棒性
        """
        device = batch_data['labels'].device 
        batch_size = len(batch_data['labels'])
        features_to_cat = []
        for modality in self.active_modalities:
            if modality == 'gfig':
                gfig_feats_list = []
                for i in range(batch_size):
                    gfigs = batch_data['gfig_imgs_list'][i] # List of Tensors
                    if len(gfigs) > 0:
                        # 堆叠该样本的所有插图: [N, 3, 224, 224]
                        gfigs_tensor = torch.stack(gfigs).to(device)
                        # 批量通过 ViT: [N, Hidden]
                        gfeats = self._extract_fig_feature(gfigs_tensor)
                        # 聚合: [1, Hidden]
                        gagg_feat = self.fig_aggregator(gfeats)
                        gfig_feats_list.append(gagg_feat)
                    else:
                        # 使用可学习的 "No-Figure" Embedding
                        gfig_feats_list.append(self.no_fig_embedding)

                gfig_feats = torch.cat(gfig_feats_list, dim=0) # [Batch, Hidden]
                features_to_cat.append(gfig_feats)
            elif modality == 'layout':
                layout_feats = self._extract_layout_feature(batch_data['layout_imgs'].to(device))
                features_to_cat.append(layout_feats)
            elif modality == 'text':
                text_inputs = {k: v.to(device) for k, v in batch_data['text_inputs'].items()}
                real_text_feats  = self._extract_text_feature(text_inputs)
                if self.training and self.modality_dropout_rate > 0:
                    # 生成一个随机掩码 [Batch, 1]
                    # 如果随机数 < dropout概率，则 mask 为 True (代表要丢弃)
                    text_drop_mask = torch.rand(batch_size, 1, device=device) < self.modality_dropout_rate
                    
                    # 扩展 embedding 以匹配 batch 大小
                    no_text_emb = self.no_text_embedding.expand(batch_size, -1)
                    
                    # 【关键替换】：如果有 Mask，用 no_text_emb 替换 real_text_feats
                    # torch.where(condition, x, y) -> 满足条件选x，否则选y
                    text_feats = torch.where(text_drop_mask, no_text_emb, real_text_feats)
                else:
                    # 验证模式或不启用 dropout 时，直接使用真实特征
                    text_feats = real_text_feats
                features_to_cat.append(text_feats)
            
            elif modality == 'table':
                table_feats_list = []
                for i in range(batch_size):
                    tables = batch_data['table_inputs_list'][i] # List of Dicts

                    # drop_modality = self.training and (torch.rand(1).item() < modality_dropout)
                    # if len(tables) > 0 and not drop_modality:
                    if len(tables) > 0:
                        # 这里由于TAPAS输入较复杂，通常逐个处理或pad后处理
                        # 为简单起见，这里逐个处理
                        t_feats = []
                        for t_input in tables:
                            t_input = {k: v.unsqueeze(0).to(device) for k, v in t_input.items()}
                            t_f = self._extract_table_feature(t_input) # [1, Hidden]
                            t_feats.append(t_f)

                        t_feats_tensor = torch.cat(t_feats, dim=0) # [M, Hidden]
                        agg_feat = self.table_aggregator(t_feats_tensor)
                        table_feats_list.append(agg_feat)
                    else:
                        table_feats_list.append(self.no_table_embedding)

                table_feats = torch.cat(table_feats_list, dim=0)
                features_to_cat.append(table_feats)

        # --- 拼接与分类 ---
        if not features_to_cat:
            raise ValueError("No modalities selected! Check Config.active_modalities.")
        
        combined = torch.cat(features_to_cat, dim=1)
        logits = self.classifier(combined)
        return logits

# ==========================================
# 3. 数据集与 Collate_fn (关键：处理变长数据)
# ==========================================

class DatasheetDataset(Dataset):
    def __init__(self, data_list,text_tokenizer, image_processor,table_tokenizer, max_text_len):
        """
        data_list: list of dicts -> [{'gfig_image_path': gfig_imgs,'fig_image_path':fig_imgs,'json_path':json_path,'layout_img_path':layout_img_path,'label': label}, ...]
        """
        self.data_list = data_list
        self.img_processor = image_processor
        self.text_tokenizer = text_tokenizer
        self.table_tokenizer = table_tokenizer
        self.max_len = max_text_len
        try:
            self.img_size = (self.img_processor.size['height'], self.img_processor.size['width'])
        except:
            try:
                self.img_size = (self.img_processor.crop_size, self.img_processor.crop_size)
            except:
                logger.warning(f"WARNING-Could not auto-detect image size from processor. Defaulting to (384, 384).")
                self.img_size = (384, 384)


    def __len__(self):
        return len(self.data_list)

    def _load_json(self, path):
        if not os.path.exists(path):
            logger.warning(f"数据文件不存在{path}")
            return []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []

    def _load_image(self, path):
        if not os.path.exists(path):
            # 路径不存在时返回灰色图片
            logger.warning(f"数据文件不存在{path}")
            return Image.new('RGB', self.img_size, (128, 128, 128))
        try:
            return Image.open(path).convert('RGB')
        except:
            return Image.new('RGB', self.img_size, (128, 128, 128))

    def __getitem__(self, idx):
        item = self.data_list[idx]
        label = torch.tensor(int(item['label']), dtype=torch.long)

        # 1. 加载 JSON 数据
        json_data = self._load_json(item['json_path'])

        # 2. 加载主图 (Layout)
        layout_img_orig = self._load_image(item['layout_img_path'])
        layout_enc = self.img_processor(images=layout_img_orig, return_tensors="pt")
        layout_img = layout_enc['pixel_values'].squeeze(0)



        # 3. 提取 Text
        raw_text = "\n\n".join([x.get("content", "") for x in json_data if x.get("category") not in ["table", "figure"] and x.get("content") is not None])
        if not raw_text.strip():
            raw_text='[EMPTY]'
        text_enc = self.text_tokenizer(
            raw_text, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_len, 
            return_tensors='pt'
        )
        text_input = {k: v.squeeze(0) for k, v in text_enc.items()}

        # 4. 提取 Figures 
        gfig_imgs = []
        gfig_paths = item.get('gfig_image_path', []) 
        if isinstance(gfig_paths, list):
            for gfig_p in gfig_paths:
                gf_img = self._load_image(gfig_p)
                gfig_imgs.append(self.img_processor(images=gf_img, return_tensors="pt")['pixel_values'].squeeze(0))



        fig_imgs = []
        fig_paths = item.get('fig_image_path', []) 
        if isinstance(fig_paths, list):
            for fig_p in fig_paths:
                f_img = self._load_image(fig_p)
                fig_imgs.append(self.img_processor(images=f_img, return_tensors="pt")['pixel_values'].squeeze(0))


        # 如果没有图，Dataset 不需要做特殊处理，返回空列表即可，Model 会处理

        # # 5. 提取 Tables
        table_inputs = []
        tables_meta = [x.get('content', '') for x in json_data if x.get("category") == "table"]
        for t_meta in tables_meta:
            if not t_meta:
                continue 
            try:
                # 使用 pandas 解析 HTML
                # read_html 返回的是 DataFrame 的列表
                dfs = pd.read_html(StringIO(t_meta))
                if not dfs: continue
                # 通常取第一个解析出的表格
                df = dfs[0]
                # --- 数据清洗 (TAPAS 的严格要求) ---
                # 1. 所有内容必须是 String 类型
                df = df.astype(str)
                # 2. 填充 NaN 为空字符串
                df = df.fillna("")
                # 3. 处理表头 (Headers)
                # 如果 HTML 没有 <thead>，Pandas 会生成 RangeIndex (0,1,2...)
                # TAPAS 需要表头也是 string
                df.columns = df.columns.astype(str)
                # 4. 截断行/列以防过大导致 OOM (TAPAS base 限制通常是 512 tokens)
                # 简单的截断策略：保留前15行，前10列
                df = df.iloc[:20, :10]
                # --- Tokenize ---
                table_enc = self.table_tokenizer(
                    table=df,
                    queries="What is the classification?", # 对于分类任务，Query 可以是固定的占位符
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_len, # TAPAS 特定长度
                    return_tensors="pt"
                )
                
                table_inputs.append({k: v.squeeze(0) for k, v in table_enc.items()})

            except Exception as e:
                logger.warning(f"Error parsing table in {item['json_path']}: {e}")
                continue

        return {
            'layout_img': layout_img,
            'text_input': text_input,
            'gfig_imgs': gfig_imgs,      # List of Tensors
            'fig_imgs':fig_imgs,
            'table_inputs': table_inputs, # List of Dicts
            'label': label
        }

def custom_collate_fn(batch):
    """
    处理变长的 Figure 和 Table 列表
    """
    layout_imgs = torch.stack([item['layout_img'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])

    # Text Input (Stacking keys)
    text_input_ids = torch.stack([item['text_input']['input_ids'] for item in batch])
    text_mask = torch.stack([item['text_input']['attention_mask'] for item in batch])
    text_inputs = {'input_ids': text_input_ids, 'attention_mask': text_mask}

    # List of Lists (不进行 Stack，因为长度不一)
    gfig_imgs_list = [item['gfig_imgs'] for item in batch]
    fig_imgs_list = [item['fig_imgs'] for item in batch]
    table_inputs_list = [item['table_inputs'] for item in batch]

    return {
        'layout_imgs': layout_imgs,
        'text_inputs': text_inputs,
        'fig_imgs_list': fig_imgs_list,
        'gfig_imgs_list':gfig_imgs_list,
        'table_inputs_list': table_inputs_list,
        'labels': labels
    }

# ==========================================
# 4. 训练与验证流程
# ==========================================

def train(model, loader, optimizer,scaler, criterion, device):
    model.train()
    # ✅ DDP 必须：设置 sampler 的 epoch 以保证每个 epoch 数据乱序不同
    loader.sampler.set_epoch(epoch)
    
    total_loss = 0
    
    # 只有主进程显示进度条，避免多卡刷屏
    if rank == 0:
        pbar = tqdm(loader, desc=f"Epoch {epoch+1} Training")
    else:
        pbar = loader

    for batch in pbar:
        # 注意：fig_imgs_list 是 list，不能 .to(device)，在 model forward 里处理
        batch_on_device = {
            'layout_imgs': batch['layout_imgs'].to(device),
            'gfig_imgs_list': batch['gfig_imgs_list'],# List 保持原样，在 model 里处理
            'text_inputs': {k: v.to(device) for k, v in batch['text_inputs'].items()},
            'labels': batch['labels'].to(device),
            'fig_imgs_list': batch['fig_imgs_list'],       # List 保持原样，在 model 里处理
            'table_inputs_list': batch['table_inputs_list'] # List 保持原样
        }
        
        labels = batch_on_device['labels']

        optimizer.zero_grad()
        with torch.amp.autocast(device_type='cuda'):
            logits = model(batch_on_device)
            loss = criterion(logits, labels)


        # 3. 反向传播
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # 记录 Loss (需要从所有卡聚合)
        reduced_loss = reduce_mean(loss, dist.get_world_size())
        total_loss += reduced_loss.item()
        
        if rank == 0:
            pbar.set_postfix({'loss': reduced_loss.item()})
            
    return total_loss / len(loader)

def evaluate(model, loader, criterion, device, threshold=0.6):
    model.eval()
    local_total_loss = 0
    local_num_batches = 0
    
    # 用于存储所有的预测结果和标签
    all_preds = []
    all_labels = []

    with torch.no_grad():
        if rank == 0: pbar = tqdm(loader, desc="Validating")
        else: pbar = loader
        
        for batch in pbar:
            batch_on_device = {
                'layout_imgs': batch['layout_imgs'].to(device),
                'gfig_imgs_list': batch['gfig_imgs_list'],
                'text_inputs': {k: v.to(device) for k, v in batch['text_inputs'].items()},
                'labels': batch['labels'].to(device),
                'fig_imgs_list': batch['fig_imgs_list'],
                'table_inputs_list': batch['table_inputs_list']
            }
            labels = batch_on_device['labels']

            # 2. 前向传播
            logits = model(batch_on_device)
            
            # 计算 Loss (Loss 计算不需要 Softmax，CrossEntropyLoss 内部自会处理)
            loss = criterion(logits, labels)
            # 聚合 Loss
            local_total_loss += loss.item()
            local_num_batches += 1

            # 收集预测结果
            probs_positive = torch.softmax(logits, dim=1)[:, 1]
            preds = (probs_positive > Config.prediction_threshold).long()
            
            all_preds.append(preds)
            all_labels.append(labels)
    
    # 拼接当前卡的结果
    local_preds = torch.cat(all_preds)
    local_labels = torch.cat(all_labels)
    
    # 2. 获取总卡数
    world_size = dist.get_world_size()
    
    # 3. 准备容器接收所有卡的数据
    # 注意：all_gather 要求所有 tensor 形状一致。
    # DistributedSampler 默认会补齐数据(Padding)，所以这里的 shape 通常是一致的。
    gathered_preds = [torch.zeros_like(local_preds) for _ in range(world_size)]
    gathered_labels = [torch.zeros_like(local_labels) for _ in range(world_size)]
    
    # 4. 执行全网汇聚
    # 此时所有卡都会暂停，直到数据交换完成
    dist.all_gather(gathered_preds, local_preds)
    dist.all_gather(gathered_labels, local_labels)
    
    # --- 【修改点 2】循环结束后，统一计算全局 Loss ---
    # 1. 转换为 Tensor 方便通信
    stats = torch.tensor([local_total_loss, local_num_batches], dtype=torch.float32, device=device)
    
    # 2. 全局求和 (所有卡的 loss 之和，所有卡的 batch 数之和)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    
    # 3. 计算全局平均
    # Global Loss = (Sum of all losses) / (Sum of all batches)
    global_sum_loss = stats[0].item()
    global_total_batches = stats[1].item()
    
    if global_total_batches > 0:
        global_avg_loss = global_sum_loss / global_total_batches
    else:
        global_avg_loss = 0.0

    # =================================================
    # 指标计算阶段 (仅主进程)
    # =================================================
    if rank == 0:
        # 拼接所有卡的数据 -> [Batch_Total]
        final_preds = torch.cat(gathered_preds).cpu().numpy()
        final_labels = torch.cat(gathered_labels).cpu().numpy()
        
        # 【严谨修正】去除 DistributedSampler 引入的 Padding 数据
        # Sampler 为了让每张卡分到一样多的数据，会自动复制末尾的数据补齐
        # 我们需要截断到真实数据集的大小
        real_length = len(loader.dataset)
        if len(final_labels) > real_length:
            # print(f"截断 Padding 数据: {len(final_labels)} -> {real_length}")
            final_preds = final_preds[:real_length]
            final_labels = final_labels[:real_length]
        # 计算各项指标
        metrics = {
            'loss': global_avg_loss,
            'acc': accuracy_score(final_labels, final_preds),
            'f1': f1_score(final_labels, final_preds, average='binary', zero_division=0),
            'precision': precision_score(final_labels, final_preds, average='binary', zero_division=0),
            'recall': recall_score(final_labels, final_preds, average='binary', zero_division=0)
        }
        return metrics
    
    else:
        # 其他进程返回 None 即可
        return None

def create_manifest_from_pkl(pkl_file,train_pkg_type, label_map):
    """创建数据清单（文本路径、图像路径、标签）"""
    "pkl数据格式:{pkgType:[{'gfig_img':gfigs_img,'fig_imgs':fig_imgs,'layout_img:'layout_img','json':'json'},...]}"
    origin_data = joblib.load(pkl_file)
    pkg_data = {}
    manifest = []
    PKG_len = 0
    for pkg_type in train_pkg_type:
        if pkg_type not in origin_data:
            logger.warning(f"Warning: {pkg_type} not found in PKL.")
            continue
        if pkg_type == "NPKG":
            NPKG_len = len(origin_data["NPKG"])
        else:
            PKG_len += len(origin_data[pkg_type])
        pkg_data[pkg_type] = origin_data[pkg_type]
    if "NPKG" in train_pkg_type:
        NPKG_max_len = min(PKG_len*5,NPKG_len)
        
        # 3. 创建一个独立的随机数生成器
        # 这样做的好处是：不会影响主程序的 random.seed()，
        # 比如不会干扰 DataLoader 的 shuffle 或者 模型的 dropout
        rng = random.Random(45)
        NPKG_shuffled_files = pkg_data["NPKG"][:]
        rng.shuffle(NPKG_shuffled_files)
        
        # 5. 截取前 target_count 个
        NPKG_selected_gimgs = NPKG_shuffled_files[:NPKG_max_len]
        pkg_data["NPKG"] = NPKG_selected_gimgs
    for pkg_type,data_list in pkg_data.items():
        if rank == 0:logger.info(f"{pkg_type}器件:{len(data_list)}条")
        for data in data_list:
            if not os.path.exists(data['layout_img']):
                logger.warning(f"不存在{data['layout_img']}")
                continue
            label = label_map[pkg_type]

            manifest.append({'gfig_image_path': data['gfig_imgs'],'fig_image_path':data['fig_imgs'],'json_path':data['json'],'layout_img_path':data['layout_img'],'label': label})
    return manifest
    
# ==========================================
# 5. 主程序入口
# ==========================================
if __name__ == "__main__":
    
    if not os.path.exists(Config.output_dir): os.makedirs(Config.output_dir,exist_ok=True)

    logger = setup_logger(Config.output_dir)
    
    # 1. Setup DDP
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    
    # 初始化 Logger (只在主进程)
    if rank == 0:
        log_config(logger, Config)
        logger.info(f"启动 DDP 训练: {world_size} GPUs")
        n_gpu = torch.cuda.device_count()
        device_ids = list(range(n_gpu))
        # 3. 获取显卡名称 (可选，方便确认)
        gpu_memorys = [{i:f"{torch.cuda.get_device_properties(i).total_memory / 1e9} GB"} for i in device_ids]
        logger.info(f"使用显卡详情: {gpu_memorys}")


    if rank == 0:
        logger.info("正在生成数据清单")
        logger.info("训练数据集分布：\n")
    train_data_list = create_manifest_from_pkl(Config.train_pkl,Config.train_pkg_type, Config.pkg_type_to_int)
    if rank == 0:logger.info("验证数据集分布：\n")
    val_data_list = create_manifest_from_pkl(Config.val_pkl,Config.train_pkg_type, Config.pkg_type_to_int)
    
    if rank == 0:logger.info(f"数据统计 | 训练集: {len(train_data_list)} | 验证集: {len(val_data_list)}")

    # 3. 加载模型
    if rank == 0:logger.info(f"正在加载模型组件...")
    model = DatasheetClassifier(
        active_modalities=Config.active_modalities,
        num_labels=Config.num_labels,
        text_model_name=Config.text_model_name,
        vision_model_name=Config.vision_model_name,
        table_model_name=Config.table_model_name
    )

    model.to(device)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    
    img_processor = AutoImageProcessor.from_pretrained(Config.vision_model_name)
    text_tokenizer = AutoTokenizer.from_pretrained(Config.text_model_name)
    table_tokenizer = TapasTokenizer.from_pretrained(Config.table_model_name)
    
    train_dataset = DatasheetDataset(train_data_list, text_tokenizer, img_processor,table_tokenizer, max_text_len=Config.max_length)
    val_dataset = DatasheetDataset(val_data_list, text_tokenizer, img_processor,table_tokenizer, max_text_len=Config.max_length)
    #  DDP 核心：使用 DistributedSampler
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    # DDP 下 shuffle=False (由 sampler 控制)，drop_last=True 推荐
    train_loader = DataLoader(train_dataset, batch_size=Config.per_device_batch_size, sampler=train_sampler, 
                              collate_fn=custom_collate_fn, num_workers=Config.num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.per_device_batch_size, sampler=val_sampler, 
                            collate_fn=custom_collate_fn, num_workers=Config.num_workers)


    # 4. 优化器
    optimizer = AdamW(model.parameters(), lr=Config.learning_rate)
    scaler = torch.cuda.amp.GradScaler() # 混合精度
    criterion = nn.CrossEntropyLoss()

    # ====================================================
    # 4. 模式选择：断点续训 (Resume)
    # ====================================================
    start_epoch = 0
    best_f1 = 0.0
    best_val_loss = 0.0
    # 5. 训练循环
    
    if rank == 0:logger.info(f"\n=====开始训练=====")
    best_f1 = 0
    for epoch in range(Config.epochs):
        if rank == 0:logger.info(f"\n=== Epoch {epoch+1}/{Config.epochs} ===")
        
        # --- 训练 ---
        train_loss = train(model, train_loader, optimizer, scaler, criterion, device)
        if rank == 0:logger.info(f"[{epoch+1} Train] Train Loss: {train_loss:.4f}")
        
        # --- 验证 ---
        res = evaluate(model, val_loader,criterion, device, threshold=Config.prediction_threshold)
        if rank == 0:
            logger.info(f"\n[{epoch+1} Epoch Eval] Threshold: {Config.prediction_threshold} | Eval Loss: {res['loss']}  | F1: {res['f1']:.4f} | Accuracy: {res['acc']:.4f} | Precision: {res['precision']:.4f} | Recall: {res['recall']:.4f}")
            # --- 保存最佳模型 ---
            if res['f1'] > best_f1 or (res['f1'] == best_f1 and res['loss'] < best_val_loss):
                best_f1 = res['f1']
                best_val_loss = res['loss']
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.module.state_dict(), # 存纯净的权重
                    'optimizer_state_dict': optimizer.state_dict(),
                    'prediction_threshold': Config.prediction_threshold,
                    'best_positive_f1': best_f1,
                    'best_val_loss': res['loss'],
                    'best_positive_acc': res['acc'],
                    'vg_train_loss': train_loss,
                    'best_positive_recall': res['recall'],
                    'scaler_state_dict':scaler.state_dict()
                }
                
                torch.save(checkpoint, os.path.join(Config.output_dir, "best_model.pth"))
                logger.info(f"-> 🌟 最佳模型已保存 (F1 score: {best_f1:.4f},{os.path.join(Config.output_dir, 'best_model.pth')})")
    if rank == 0:
        model_new_name = f"best_model_{'_'.join(Config.active_modalities)}_{'_'.join(Config.train_pkg_type)}_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}_f1_{round(best_f1, 4)}.pth"
        os.rename(os.path.join(Config.output_dir, "best_model.pth"), os.path.join(Config.output_dir, model_new_name))
        logger.info(f"-> 🌟 最终模型已保存 :{os.path.join(Config.output_dir, model_new_name)}")
        logger.info("\n训练结束。")
    cleanup_ddp()
