# 四塔分类：数据标注与训练流程

## 一、数据自动化标注流程

1. OCR 解析 PDF（外部服务）
   - 输入：包含 PDF 的文件夹
   - 输出：每个 PDF 的 OCR 结果（示例见 `train/four_tower_cls/raw/image.png`）

2. PDF 拆成单页图片
   - 脚本：`train/four_tower_cls/raw/pdf_to_images.py`
   - 输入：PDF 文件
   - 输出：单页图片文件

3. 生成图像/文本/插图分类标签
   - 脚本：`train/four_tower_cls/raw/gen_img_txt_fig_cls_labels.py`
   - 输入：单页图片 + OCR 解析结果（含 PDF 的文件夹）
   - 输出：按包型组织的 `img_txt_cls/`、`fig_cls/`、`gfig_cls/` 目录及标签信息
   - 说明：该流程为复用代码，训练和标注都可使用

4. 生成训练/验证 pkl
   - 脚本：`train/four_tower_cls/raw/gen_pkl_from_dirs.py`
   - 输出：`train_*.pkl`、`val_*.pkl`，格式见 `train/four_tower_cls/raw/train_four_tower_cls.py`

5. （可选）图片去重与清洗
   - 脚本：`train/four_tower_cls/raw/filter_images.py`
   - 用于剔除重复图像，避免训练数据冗余

## 二、训练流程

1. 准备数据
   - 使用上面的标注流程生成 `train_*.pkl`、`val_*.pkl`

2. 配置训练参数
   - 脚本：`train/four_tower_cls/raw/train_four_tower_cls.py`
   - 重点修改：
     - `Config.train_pkl` / `Config.val_pkl`：训练/验证 pkl 路径
     - `Config.train_pkg_type`：参与训练的包型列表（含 `NPKG` 则会进行负样本截取）
     - `Config.active_modalities`：启用模态（`gfig`/`layout`/`text`/`table`）
     - `Config.output_dir`：模型与日志输出目录
     - `Config.per_device_batch_size` / `Config.epochs` / `Config.learning_rate`

3. 启动训练
   - 单卡：
     - `python train/four_tower_cls/raw/train_four_tower_cls.py`
   - 多卡（DDP）：
     - `torchrun --nproc_per_node=<GPU数量> train/four_tower_cls/raw/train_four_tower_cls.py`

4. 训练产物
   - 输出目录：`Config.output_dir`
   - 模型权重：训练结束会保存 `best_model_<modality>_<pkg>_<time>_f1_<score>.pth`
   - 日志：`training_log_<timestamp>.txt`
