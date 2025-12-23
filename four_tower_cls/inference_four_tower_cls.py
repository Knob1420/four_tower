import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoImageProcessor, AutoTokenizer, TapasTokenizer
import numpy as np
from tqdm import tqdm
import pandas as pd
from io import StringIO
import os, json
import joblib
from PIL import Image
import torch.nn.functional as F
import datetime
import logging,sys,shutil
import torch.multiprocessing

# ==========================================
# 1. 配置参数 (请根据实际情况修改)
# ==========================================
class InferenceConfig:
    # --- 路径配置 ---
    # 1. 训练好的模型权重路径 (.pth)
    # 必改
    checkpoint_path = "/mnt/data1/zzl/four_tower/modality_gfig_table_layout/best_model_gfig_table_layout_QFP_SC_NPKG_QFN_SOP_20251215_1634_f1_0.9956.pth" 
    active_modalities = [name for name in os.path.basename(checkpoint_path).split("_")[2:-5] if name in ["gfig", "layout", "text", "table"]]
    # 2. 需要推理的数据集 PKL 文件
    target_pkl = '/mnt/data1/dy/OCR/yj/labels/img_txt_fig_cls_1128/test_QFP_QFN_SOP_SC_OQFN_OQFP_NPKG.pkl'
    target_pkg_types = [name for name in os.path.basename(target_pkl)[:-4].split("_") if name in ["NPKG", "SC", "QFN", "OQFN","QFP", "OQFP", "SOP", "SF","SD", "BGA", "DIP", "PLCC",'SR','DFN','SX','SL']]
    # 3. 结果保存路径
    prediction_threshold = 0.4
    output_dir = os.path.join(os.path.dirname(checkpoint_path),"infer_output")
    output_csv = os.path.join(output_dir,f"{os.path.basename(checkpoint_path)[:-4]}_{'_'.join(target_pkg_types)}_{prediction_threshold}_inference_results.csv")
    output_error_dir = os.path.join(output_dir,f"{os.path.basename(checkpoint_path)[:-4]}_{'_'.join(target_pkg_types)}_{prediction_threshold}_inference_error_case")
    # output_right_dir = os.path.join(output_dir,f"{os.path.basename(checkpoint_path)[:-4]}_{'_'.join(target_pkg_types)}_{prediction_threshold}_inference_right_case")
    # --- 数据类型 ---  
    标签映射 (需与训练时保持一致)
    pkg_type_to_int = {
        'NPKG': 0, 'SC': 1, 'QFN': 1,'OQFN': 1, 'QFP':1,'OQFP':1, 'SOP':1, 
        'SF':1, 'SD':1, 'BGA':1, 'DIP':1, 'PLCC':1,'SR':1,'DFN':1,'SX':1,'SL':1
    }


    overlay_img = Image.open("/mnt/data1/dy/OCR/yj/labels/img_txt_fig_cls_1128/overlay_img.jpg").convert('RGB')
    
    # --- 模型配置 (必须与训练时一致) ---
    vision_model_name = "google/vit-base-patch16-384"
    text_model_name = 'bert-base-uncased'
    table_model_name = 'google/tapas-base'
    num_labels = 2
    max_length = 512
    
    # --- 硬件与批处理 ---
    batch_size = 32        # 单卡显存允许的情况下尽量大
    num_workers = 4
    device = "cuda:0"      # 指定使用的 GPU


try:
    torch.multiprocessing.set_sharing_strategy('file_system')
except RuntimeError:
    pass

def setup_logger(output_dir):
    """
    配置 logger: 同时输出到控制台和日志文件
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir,exist_ok=True)
    
    # 生成带时间戳的日志文件名
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(output_dir, f"inference_log_{timestamp}.txt")

    logger = logging.getLogger("InferenceLogger")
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
    logger.info("🛠️  INFERENCE CONFIGURATION")
    logger.info("="*30)
    for key in dir(config_class):
        if not key.startswith("__"):
            value = getattr(config_class, key)
            logger.info(f"{key}: {value}")
    logger.info("="*30 + "\n")

# ==========================================
# 2. 模型定义 (必须保持完全一致)
# ==========================================
class AttentionAggregation(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, features):
        if features.size(0) == 0:
            return None
        attn_weights = self.attention(features)
        attn_weights = torch.softmax(attn_weights, dim=0)
        aggregated = torch.sum(features * attn_weights, dim=0, keepdim=True)
        return aggregated

class DatasheetClassifier(nn.Module):
    def __init__(self, active_modalities, num_labels=2,
                 text_model_name='bert-base-uncased',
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
            nn.Linear(512, num_labels)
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
                features_to_cat.append(real_text_feats)
            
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
# 3. 数据集与 Collate_fn
# ==========================================
class DatasheetDataset(Dataset):
    def __init__(self, data_list,text_tokenizer, image_processor,table_tokenizer, max_text_len):
        self.data_list = data_list
        self.img_processor = image_processor
        self.text_tokenizer = text_tokenizer
        self.table_tokenizer = table_tokenizer
        self.max_len = max_text_len
        try:
            self.img_size = (self.img_processor.size['height'], self.img_processor.size['width'])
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
            with open(path, 'r', encoding='utf-8') as f: return json.load(f)
        except: return []

    def _load_image(self, path):
        if not os.path.exists(path):
            logger.warning(f"数据文件不存在{path}")
            return Image.new('RGB', self.img_size, (128, 128, 128))
        try:
            return Image.open(path).convert('RGB')
        except:
            return Image.new('RGB', self.img_size, (128, 128, 128))


    def _load_layout_image(self, base_img_path,json_data,overlay_img):
        if not os.path.exists(base_img_path):
            # 路径不存在时返回灰色图片
            logger.warning(f"数据文件不存在{base_img_path}")
            return Image.new('RGB', self.img_size, (128, 128, 128))
        try:
            base_img = Image.open(base_img_path).convert('RGB')
            img_w, img_h = base_img.size
            for item in json_data:
                # 筛选 category
                if item.get('category') == 'figure':
                    rrect = item.get('rrect')
                    rel_x1, rel_y1, rel_x2, rel_y2 = rrect
                    abs_x1 = int(rel_x1 * img_w)
                    abs_y1 = int(rel_y1 * img_h)
                    abs_x2 = int(rel_x2 * img_w)
                    abs_y2 = int(rel_y2 * img_h)
                    paste_x = abs_x1
                    paste_y = abs_y1
                    target_w = abs_x2 - abs_x1
                    target_h = abs_y2 - abs_y1
                    try:
                        resized_overlay = overlay_img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
                        base_img.paste(resized_overlay, (paste_x, paste_y))
                    except Exception as e:
                        print(f"处理{base_img_path}坐标时出错: {e}")
            return base_img
        except:
            return Image.new('RGB', self.img_size, (128, 128, 128))


    def __getitem__(self, idx):
        item = self.data_list[idx]
        label = torch.tensor(int(item['label']), dtype=torch.long)
        json_data = self._load_json(item['json_path'])
        # Layout
        layout_img_orig = self._load_image(item['layout_img_path'])
        # layout_img_orig = self._load_layout_image(item['layout_img_path'],json_data,InferenceConfig.overlay_img)
        layout_enc = self.img_processor(images=layout_img_orig, return_tensors="pt")
        layout_img = layout_enc['pixel_values'].squeeze(0)

        # Text
        raw_text = "\n\n".join([x.get("content", "") for x in json_data if x.get("category") not in ["table", "figure"] and x.get("content") is not None])
        if not raw_text.strip(): raw_text='[EMPTY]'
        text_enc = self.text_tokenizer(raw_text, padding='max_length', truncation=True, max_length=self.max_len, return_tensors='pt')
        text_input = {k: v.squeeze(0) for k, v in text_enc.items()}

        # G-Figure
        gfig_imgs = []
        gfig_paths = item.get('gfig_image_path', []) 
        if isinstance(gfig_paths, list):
            for gfig_p in gfig_paths:
                gf_img = self._load_image(gfig_p)
                gfig_imgs.append(self.img_processor(images=gf_img, return_tensors="pt")['pixel_values'].squeeze(0))


        # Figures List
        fig_imgs = []
        fig_paths = item.get('fig_image_path', []) 
        if isinstance(fig_paths, list):
            for fig_p in fig_paths:
                f_img = self._load_image(fig_p)
                fig_imgs.append(self.img_processor(images=f_img, return_tensors="pt")['pixel_values'].squeeze(0))

        # Tables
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
            'gfig_imgs': gfig_imgs,
            'fig_imgs':fig_imgs,
            'table_inputs': table_inputs,
            'label': label,
            'layout_img_path': item['layout_img_path'] # Hack: 把路径透传出来方便记录结果
        }

def custom_collate_fn(batch):
    layout_imgs = torch.stack([item['layout_img'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    text_input_ids = torch.stack([item['text_input']['input_ids'] for item in batch])
    text_mask = torch.stack([item['text_input']['attention_mask'] for item in batch])
    text_inputs = {'input_ids': text_input_ids, 'attention_mask': text_mask}
    gfig_imgs_list = [item['gfig_imgs'] for item in batch]
    fig_imgs_list = [item['fig_imgs'] for item in batch]
    table_inputs_list = [item['table_inputs'] for item in batch]
    
    # 额外收集路径
    paths = [item['layout_img_path'] for item in batch]

    return {
        'layout_imgs': layout_imgs,
        'text_inputs': text_inputs,
        'fig_imgs_list': fig_imgs_list,
        'gfig_imgs_list':gfig_imgs_list,
        'table_inputs_list': table_inputs_list,
        'labels': labels,
        'paths': paths
    }

# ==========================================
# 4. 数据加载辅助函数
# ==========================================
def create_inference_manifest(pkl_file, target_pkg_type, label_map):
    """
    推理模式：加载所有数据，不进行随机截断 (shuffle=False)
    """
    origin_data = joblib.load(pkl_file)
    manifest = []
    for pkg_type in target_pkg_type:
        if pkg_type not in origin_data:
            logger.warning(f"Warning: {pkg_type} not found in PKL.")
            continue
            
        data_list = origin_data[pkg_type]
        logger.info(f"  - {pkg_type}: {len(data_list)} samples")
        
        for data in data_list:
            label = label_map.get(pkg_type, 0)
            manifest.append({
                'gfig_image_path': data['gfig_imgs'],
                'fig_image_path': data['fig_imgs'],
                'json_path': data['json'],
                'layout_img_path': data['layout_img'],
                'label': label
            })
    return manifest



if __name__ == "__main__":
    logger = setup_logger(InferenceConfig.output_dir)
    log_config(logger, InferenceConfig)
    # 1. 设置设备
    device = torch.device(InferenceConfig.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using Device: {device}")

    # 2. 准备数据
    test_data_list = create_inference_manifest(
        InferenceConfig.target_pkl, 
        InferenceConfig.target_pkg_types, 
        InferenceConfig.pkg_type_to_int
    )
    logger.info(f"Total samples for inference: {len(test_data_list)}")

    img_processor = AutoImageProcessor.from_pretrained(InferenceConfig.vision_model_name)
    text_tokenizer = AutoTokenizer.from_pretrained(InferenceConfig.text_model_name)
    table_tokenizer = TapasTokenizer.from_pretrained(InferenceConfig.table_model_name)

    dataset = DatasheetDataset(test_data_list, text_tokenizer, img_processor, table_tokenizer, max_text_len=InferenceConfig.max_length)
    
    # 推理不需要 shuffle，drop_last=False 保证预测所有数据
    dataloader = DataLoader(
        dataset, 
        batch_size=InferenceConfig.batch_size, 
        shuffle=False, 
        collate_fn=custom_collate_fn, 
        num_workers=InferenceConfig.num_workers,
        drop_last=False
    )

    # 3. 加载模型
    logger.info("Loading model...")
    model = DatasheetClassifier(
        active_modalities=InferenceConfig.active_modalities,
        num_labels=InferenceConfig.num_labels,
        text_model_name=InferenceConfig.text_model_name,
        vision_model_name=InferenceConfig.vision_model_name,
        table_model_name=InferenceConfig.table_model_name
    )
    
    # 加载权重
    if os.path.exists(InferenceConfig.checkpoint_path):
        checkpoint = torch.load(InferenceConfig.checkpoint_path, map_location='cpu')
        # 如果保存的是 state_dict
        state_dict = checkpoint['model_state_dict']
        
        # 处理 DDP 保存时可能带有的 'module.' 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k 
            new_state_dict[name] = v
        
        model.load_state_dict(new_state_dict)
        logger.info("✅ Model weights loaded successfully.")
    else:
        raise FileNotFoundError(f"Checkpoint not found at {InferenceConfig.checkpoint_path}")

    model.to(device)
    model.eval()

    # 4. 推理循环
    results = []
    logger.info("Starting inference...")
    
    with torch.no_grad():
        for batch in tqdm(dataloader):
            # 数据移至 GPU
            batch_on_device = {
                'layout_imgs': batch['layout_imgs'].to(device),
                'gfig_imgs_list': batch['gfig_imgs_list'],
                'text_inputs': {k: v.to(device) for k, v in batch['text_inputs'].items()},
                'labels': batch['labels'].to(device),
                'fig_imgs_list': batch['fig_imgs_list'],
                'table_inputs_list': batch['table_inputs_list']
            }

            # 前向计算
            logits = model(batch_on_device)
            probs = F.softmax(logits, dim=1)
            labels = batch['labels'].numpy() # 真实标签
            paths = batch['paths']           # 图片路径
            # 获取 Class 1 的概率
            if InferenceConfig.num_labels ==2:
                pos_probs = probs[:, 1].cpu().numpy()
                preds = (pos_probs > InferenceConfig.prediction_threshold).astype(int)
                # 收集结果
                for path, label, pred, prob in zip(paths, labels, preds, pos_probs):
                    results.append({
                        "layout_img_path": path,
                        "gt_label": label,
                        "pred_label": pred,
                        "prob_class_1": round(prob, 4),
                        "is_correct": int(label == pred)
                    })
            else:
                preds = torch.argmax(probs, dim=1).cpu().numpy()
                max_probs = torch.max(probs, dim=1).values.cpu().numpy()
                for path, label, pred, prob in zip(paths, labels, preds, max_probs):
                    results.append({
                        "layout_img_path": path,
                        "gt_label": int(label),
                        "pred_label": int(pred),
                        "confidence": round(float(prob), 4), # 预测类别的置信度
                        "is_correct": int(label == pred)
                    })





    # 5. 保存结果
    df = pd.DataFrame(results)
    acc = df['is_correct'].mean()
    csv_name = f'{InferenceConfig.output_csv[:-4]}_acc_{acc:.4f}.csv'
    df.to_csv(csv_name, index=False, encoding='utf-8-sig')
    logger.info(f"Results saved to {csv_name}")
    logger.info(f"Overall Accuracy: {acc:.4f}")

    # 获取error case
    error_cases = [result["layout_img_path"] for result in results if result["is_correct"] == 0]
    os.makedirs(InferenceConfig.output_error_dir,exist_ok=True)
    for case in error_cases:
        shutil.copy(case,InferenceConfig.output_error_dir)
    # right_cases = [result["layout_img_path"] for result in results if result["is_correct"] == 1]
    # os.makedirs(InferenceConfig.output_right_dir,exist_ok=True)
    # for case in right_cases:
    #     shutil.copy(case,InferenceConfig.output_right_dir)

    #也可以通过pred_label来复制，这样就获取了模型预标注的labels