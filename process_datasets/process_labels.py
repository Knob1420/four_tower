# -*- coding: utf-8 -*-  # 文件编码声明
"""
Created on Tue Oct 21 15:10:11 2025

@author: ZJ
"""

# 脚本整体：扁平化原始标注、修正坐标、裁剪 OCR、调用接口识别、参数映射、生成描述、整理需人工修复文件。

import glob, os, json, io, base64, shutil, copy, re  # 标准库导入
from PIL import Image  # 图像处理
import numpy as np  # 数值计算
import pandas as pd  # Excel 读取
from steps.ocr_utils import rects_inte_rects  # 矩形交集工具

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is missing
    def tqdm(iterable, **kwargs):
        return iterable


# 以下为不同批次配置，后面的会覆盖前面的，实际生效的是最后一组。
# label_dir0 = 'labels/QFP_1017_a0'
# label_dir1 = 'labels/QFP_1017_a1'
# ocr_dir = 'labels/QFP_1017_a1_ocr'
# valid_ocr_dir = 'labels/QFP_1017校验后/可用数据'
# label_dir2 = 'labels/QFP_1017_a2'
# fixed_label_dir2 = 'labels/QFP_1017_a2_fixed'
# md_dir = 'labels/QFP_1017_output'

# label_dir0 = 'labels/SC_1029_a0'
# label_dir1 = 'labels/SC_1029_a1'
# ocr_dir = 'labels/SC_1029_a1_ocr'
# valid_ocr_dir = 'labels/SC_1029_a1_ocr'
# label_dir2 = 'labels/SC_1029_a2'
# fixed_label_dir2 = 'labels/SC_1029_a2_fixed'
# md_dir = 'labels/SC_1029_output'

# label_dir0 = 'labels/SD_1031_a0'
# label_dir1 = 'labels/SD_1031_a1'
# ocr_dir = 'labels/SD_1031_a1_ocr'
# valid_ocr_dir = 'labels/SD_1031_a1_ocr'
# label_dir2 = 'labels/SD_1031_a2'
# fixed_label_dir2 = 'labels/SD_1031_a2_fixed'
# md_dir = 'labels/SD_1031_output'

# label_dir0 = 'labels/QFP_1103_a0'
# label_dir1 = 'labels/QFP_1103_a1'
# ocr_dir = 'labels/QFP_1103_a1_ocr'
# valid_ocr_dir = 'labels/QFP_1103_a1_ocr_fixed'
# label_dir2 = 'labels/QFP_1103_a2'
# fixed_label_dir2 = 'labels/QFP_1103_a2_fixed'
# md_dir = 'labels/QFP_1103_output'

label_dir0 = 'labels/QFN_1123_未审核_a0'  # QFN 批次的原始 a0
label_dir1 = 'labels/QFN_1123_a1'  # QFN 坐标修正后 a1
ocr_dir = 'labels/QFN_1123_a1_ocr'  # QFN OCR 裁剪输出目录
valid_ocr_dir = 'labels/QFN_1123_a1_ocr_fixed'  # QFN OCR 校验后文本
label_dir2 = 'labels/QFN_1123_a2'  # QFN 参数映射后 a2
fixed_label_dir2 = 'labels/QFN_1123_a2_fixed'  # QFN 需人工修的输出
md_dir = 'labels/QFN_1123_output'  # QFN 布局检测输出

label_dir0 = 'labels/SOP_1129_a0'  # SOP 批次的原始 a0（覆盖上面）
label_dir1 = 'labels/SOP_1129_a1'  # SOP a1
ocr_dir = 'labels/SOP_1129_a1_ocr'  # SOP 裁剪 OCR 目录
valid_ocr_dir = 'labels/SOP_1129_a1_ocr_fixed'  # SOP 校验后 OCR 文本
label_dir2 = 'labels/SOP_1129_a2'  # SOP 参数映射目录
fixed_label_dir2 = 'labels/SOP_1129_a2_fixed'  # SOP 需人工修目录
md_dir = 'labels/SOP_1129_output'  # SOP 布局检测输出

input_dir = label_dir0  # 设定输入目录为 a0
output_dir = label_dir1  # 输出目录为 a1
os.makedirs(output_dir, exist_ok=True)  # 创建 a1
label_names = glob.glob(os.path.join(input_dir, '**', '*.json'), recursive=True)  # 递归拿到所有 json
for label_name in tqdm(label_names, desc='Flatten json', unit='file'):  # 遍历并扁平化 json
    os.rename(label_name, os.path.join(input_dir, os.path.basename(label_name)))
img_names = glob.glob(os.path.join(input_dir, '**', '*.jpg'), recursive=True)  # 递归拿到所有 jpg
for img_name in tqdm(img_names, desc='Flatten images', unit='file'):  # 遍历并扁平化 jpg
    os.rename(img_name, os.path.join(input_dir, os.path.basename(img_name)))
    
label_names = glob.glob(os.path.join(input_dir, '**', '*.json'), recursive=True)  # 重新枚举 json
for label_name in tqdm(label_names, desc='Fixing label metadata', unit='file'):  # 逐个修正标注
    with open(label_name, 'r', encoding='utf-8') as f:  # 打开 json
        label = json.load(f)
    img_name = label_name[:-5] + '.jpg'  # 对应图片名
    try:
        assert os.path.basename(img_name) == os.path.basename(label['imagePath'])  # 校验 imagePath 与文件名一致
    except:
        print(f'The image data and name of {label_name} do not match. Double-check the output file.\n')  # 提示不一致
        os.rename(img_name, img_name+'error')  # 标记异常图片
        os.rename(label_name, label_name+'error')  # 标记异常标签
        continue  # 跳过该文件
    pil_img = Image.open(img_name)  # 打开图片
    
    buffered = io.BytesIO()  # 创建内存缓冲
    pil_img.save(buffered, format="PNG")  # 转 PNG 写入缓冲
    img_bytes = buffered.getvalue()  # 取字节
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")  # 转 base64
    label['imageData'] = img_b64  # 写回 imageData
    ratio = label['imageWidth'] / pil_img.width  # 计算标注与真实宽度比例
    
    for shape in tqdm(label['shapes'], desc=f'Shapes {os.path.basename(label_name)}', leave=False):  # 遍历框，按比例还原坐标
        shape['points'] = (np.array(shape['points']) / ratio).tolist()
    label['imageWidth'] = pil_img.width  # 更新真实宽
    label['imageHeight'] = pil_img.height  # 更新真实高
    
    with open(os.path.join(output_dir, os.path.basename(label_name)), 'w', encoding='utf-8') as f:  # 写入 a1 标签
        json.dump(label, f)
    shutil.copy(img_name, os.path.join(output_dir, os.path.basename(img_name)))  # 复制图片到 a1
    

def add_idx_to_ocr_imgs(ocr_dir):  # 为 OCR 裁剪图添加递增编号前缀
    img_names = glob.glob(os.path.join(ocr_dir, '*.jpg'))  # 查找 jpg
    img_basenames = [os.path.basename(name) for name in img_names]  # 取基名
    indexed = list(map(lambda x: x.split('_')[0].isnumeric() and len(x.split('_')[0]) == len(str(len(img_names))), img_basenames))  # 判断是否已编号
    for i, name in enumerate(tqdm(img_names, desc='Indexing OCR crops')):  # 遍历文件
        if not indexed[i]:  # 未编号则重命名
            os.rename(name, os.path.join(os.path.dirname(name), '{}_{}'.format(str(i).zfill(len(str(len(img_names)))), os.path.basename(name))))
            name = name[:-4]+'.png'  # 检查同名 png
            if os.path.exists(name): os.rename(name, os.path.join(os.path.dirname(name), '{}_{}'.format(str(i).zfill(len(str(len(img_names)))), os.path.basename(name))))
            name = name[:-4]+'.txt'  # 检查同名 txt
            if os.path.exists(name): os.rename(name, os.path.join(os.path.dirname(name), '{}_{}'.format(str(i).zfill(len(str(len(img_names)))), os.path.basename(name))))


def remove_idx_to_ocr_imgs(ocr_dir):  # 去掉裁剪图文件名中的编号前缀
    img_names = glob.glob(os.path.join(ocr_dir, '*.jpg'))  # 查找 jpg
    img_basenames = [os.path.basename(name) for name in img_names]  # 取基名
    indexed = list(map(lambda x: x.split('_')[0].isnumeric() and len(x.split('_')[0]) == len(str(len(img_names))), img_basenames))  # 判断是否已编号
    for i, name in enumerate(tqdm(img_names, desc='Removing OCR indices')):  # 遍历文件
        if indexed[i]:  # 已编号则移除前缀
            os.rename(name, os.path.join(os.path.dirname(name), '_'.join(os.path.basename(name).split('_')[1:])))
            name = name[:-4]+'.png'  # 同步 png
            if os.path.exists(name):  os.rename(name, os.path.join(os.path.dirname(name), '_'.join(os.path.basename(name).split('_')[1:])))
            name = name[:-4]+'.txt'  # 同步 txt
            if os.path.exists(name):  os.rename(name, os.path.join(os.path.dirname(name), '_'.join(os.path.basename(name).split('_')[1:])))

input_dir = label_dir1  # OCR 裁剪的输入（a1）
output_dir = ocr_dir  # OCR 裁剪输出目录
os.makedirs(output_dir, exist_ok=True)  # 创建输出目录
remove_idx_to_ocr_imgs(output_dir)    # 先清除已有编号
label_names = glob.glob(os.path.join(input_dir, '*.json'))  # 获取 a1 标签
for label_name in tqdm(label_names, desc='Cropping OCR patches', unit='label'):  # 遍历标签
    with open(label_name, 'r', encoding='utf-8') as f:  # 读取标签
        label = json.load(f)
    img_name = label_name[:-5] + '.jpg'  # 对应图片
    pil_img = Image.open(img_name)  # 打开图片
    for i_shape, shape in enumerate(tqdm(label['shapes'], desc=f'Shapes {os.path.basename(label_name)}', leave=False)):  # 遍历每个框
        xmin, ymin, xmax, ymax = np.array(shape['points']).reshape(-1)  # 展开坐标
        if xmin > xmax: xmin, xmax = xmax, xmin  # 纠正左右
        if ymin > ymax: ymin, ymax = ymax, ymin  # 纠正上下
        cropped_img = pil_img.crop((xmin, ymin, xmax, ymax))  # 裁剪图块
        # j_shape_str = str(j_shape).zfill(len(str(num_shapes)))  # 旧变量（保留注释）
        i_shape_str = str(i_shape).zfill(len(str(len(label['shapes']))))  # 生成序号
        cropped_img.save(os.path.join(output_dir, '{}_{}.jpg'.format(os.path.basename(img_name[:-4]), i_shape_str)))  # 保存裁剪图
add_idx_to_ocr_imgs(output_dir)  # 统一加编号


from openai import OpenAI  # 导入 OpenAI 客户端

prompt = '''
识别出图中文字，除了识别结果外不要输出其他任何内容。
'''  # OCR 提示词

MODEL = "gpt-4o"  # 模型名称
API_KEY = "sk-ITbrL7r445hqhrq9sjFpUv6ojDcj3F5rV1BNjkruA6tWPmDk"  # 明文 API 密钥（存在泄露风险）
# API_KEY = "sk-abjRTgdRH61CLlqWuVyVG7TTujDTrY3IXygmErxI5JyLJy52"  # 备用密钥
# API_KEY = "sk-11ZzkkKQ0eyY3QfNOUI47F9JaFRliJUjiiOzIt0C8vognI7l"
# API_KEY = "sk-fmsuo1haanQTW8GX5pxpVPR6SuzWwGJPvj4UMDNhlPskUoQm"
# API_KEY = "sk-ST2qKAFukuNSpTGTLtrJCgx2gdOUbBYZbqZB6RbOOaUruAEi"
# API_KEY = "sk-rhbTxB6mBqbom3gDtTTX5aloBKwY7L5P2vodbVMzkusF3HWp"
API_BASE_URL = "https://openai.sohoyo.io/v1"  # API 基础 URL
REQUEST_TIMEOUT = 100  # 请求超时时间

client = OpenAI(
        api_key=API_KEY,
        base_url=API_BASE_URL
    )  # 初始化客户端
img_names = glob.glob(os.path.join(ocr_dir, '**/*.jpg'), recursive=True)  # 遍历裁剪图
for i, img_name in enumerate(tqdm(img_names, desc='Running OCR', unit='image')):  # 逐张调用 OCR
    try:
        print(i)  # 输出索引
        res_name = os.path.join(ocr_dir, '{}.txt'.format(os.path.basename(img_name)[:-4]))  # 结果文件名
        if os.path.exists(res_name):  # 已存在结果则跳过
            print('skipped {}'.format(res_name))
            continue
        else:
            print('result saved to {}'.format(res_name))  # 提示输出路径
        pil_img = Image.open(img_name)  # 打开图像
        # img = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)  # 备用 OpenCV 处理
        buffered = io.BytesIO()  # 缓冲区
        pil_img.save(buffered, format="PNG")  # 保存为 PNG 到内存
        b64_img = (base64.b64encode(buffered.getvalue()).decode("utf-8"))  # 编码 base64
        messages = [  # 构造对话消息
                    {
                          "role": "user",
                          "content": [
                              {
                                  "type": "text",
                                   "text": prompt
                              },
                              {
                                  "type": "image_url",
                                  "image_url": {
                                      "url": f"data:image/png;base64,{b64_img}"
                                  }
                              }
                          ]
                      }
                  ]
                  
        response = client.chat.completions.create(  # 调用 Chat Completions 接口
                              model=MODEL,
                              messages=messages,
                              max_tokens=10000,
                              timeout=REQUEST_TIMEOUT,
                              temperature=0,
                              top_p=1
                          )
        content = response.choices[0].message.content.strip()  # 提取文本内容
        res = content  # OCR 结果
        print('result:\n', res)  # 打印结果
        os.makedirs(os.path.dirname(res_name), exist_ok=True)  # 确保目录存在
        with open(res_name, 'w', encoding='utf-8') as f:  # 写入 txt
            f.write(res)
    except Exception as e:  # 捕获异常
        print(str(e))
        

def convert_superscript_subscript(text):  # 将上下标字符转换为普通字符
    """
    使用正则表达式高效替换上标和下标字符
    """
    conversion_map = {  # 完整替换映射
        # 下标数字
        '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
        '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
        # 上标数字
        '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
        '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
        # 下标字母和符号
        'ₐ': 'a', 'ₑ': 'e', 'ₕ': 'h', 'ᵢ': 'i', 'ⱼ': 'j',
        'ₖ': 'k', 'ₗ': 'l', 'ₘ': 'm', 'ₙ': 'n', 'ₒ': 'o',
        'ₚ': 'p', 'ᵣ': 'r', 'ₛ': 's', 'ₜ': 't', 'ᵤ': 'u',
        'ᵥ': 'v', 'ₓ': 'x', '₋': '-', '₊': '+', '₌': '=',
        '₍': '(', '₎': ')',
        # 上标字母和符号
        'ᴬ': 'A', 'ᴮ': 'B', 'ᴰ': 'D', 'ᴱ': 'E', 'ᴳ': 'G',
        'ᴴ': 'H', 'ᴵ': 'I', 'ᴶ': 'J', 'ᴷ': 'K', 'ᴸ': 'L',
        'ᴹ': 'M', 'ᴺ': 'N', 'ᴼ': 'O', 'ᴾ': 'P', 'ᴿ': 'R',
        'ᵀ': 'T', 'ᵁ': 'U', 'ⱽ': 'V', 'ᵂ': 'W',
        'ᵃ': 'a', 'ᵇ': 'b', 'ᶜ': 'c', 'ᵈ': 'd', 'ᵉ': 'e',
        'ᶠ': 'f', 'ᵍ': 'g', 'ʰ': 'h', 'ⁱ': 'i', 'ʲ': 'j',
        'ᵏ': 'k', 'ˡ': 'l', 'ᵐ': 'm', 'ⁿ': 'n', 'ᵒ': 'o',
        'ᵖ': 'p', 'ʳ': 'r', 'ˢ': 's', 'ᵗ': 't', 'ᵘ': 'u',
        'ᵛ': 'v', 'ʷ': 'w', 'ˣ': 'x', 'ʸ': 'y', 'ᶻ': 'z',
        '⁺': '+', '⁻': '-', '⁼': '=', '⁽': '(', '⁾': ')'
    }
    pattern = re.compile('|'.join(re.escape(char) for char in conversion_map.keys()))  # 构造正则模式
    def replace_match(match):  # 替换回调
        return conversion_map[match.group()]
    return pattern.sub(replace_match, text)  # 完成替换


input_dir = label_dir1  # 参数映射输入（a1）
output_dir = label_dir2  # 参数映射输出（a2）
os.makedirs(output_dir, exist_ok=True)  # 创建 a2 目录

param_template_name = 'labels/器件参数模板1020.xlsx'  # 初始模板（随即被覆盖）
param_template_name = 'labels/器件参数模板1031.xlsx'  # 最终使用的模板
# pkg_type = 'SC'  # 可能的包类型
pkg_type = 'SD'
pkg_type = 'QFP'
pkg_type = 'QFN'  # 最终使用的包类型
df_param = pd.read_excel(param_template_name, sheet_name=pkg_type)  # 读取模板数据
param_code_to_key = {k: v.replace('_max', '') for k, v in dict(df_param[['参数', '参数列表']].dropna().values).items()}  # 参数码映射中文名
param_code_to_key['SIZE_CODE'] = '型号'  # 特殊补充
param_codes = copy.deepcopy(list(param_code_to_key.keys()))  # 复制键列表
for k in param_codes:  # 兼容下划线/空格两种写法
    if '_' in k: param_code_to_key[k.replace('_', ' ')] = param_code_to_key[k]
    if ' ' in k: param_code_to_key[k.replace(' ', '_')] = param_code_to_key[k]

label_names = glob.glob(os.path.join(input_dir, '*.json'))  # a1 标签列表
txt_names = glob.glob(os.path.join(valid_ocr_dir, '*.txt'))  # 已校验的 OCR 文本
txt_bn_to_obn = {'_'.join(os.path.basename(txt_name).split('_')[1:]): os.path.basename(txt_name) for txt_name in txt_names}  # 去编号->原名映射

kw_to_vendor = {  # 厂商关键字映射到统一名称
    'TMI': 'TOLL Microelectronic',
    'Micron': 'Micron',
    'GT': 'Giantec Semiconductor',
    'NewCo Semi':'NewCo Semi',
    'MURATA': 'muRata',
    'AVX': 'AVX',
    'KEMET': 'KEMET',
    'YAGEO': 'YAGEO',
    'WALSON': 'PSA',
    'WALSIN': 'PSA',
    'AMOTECH': 'AMO|AMOTECH',
    'TDK': 'TDK',
    'TAIYO YUDEN': 'TAIYO YUDEN',
    'SAMSUNG': 'SAMSUNG',
    '富捷': 'FOSAN SEMICONDUCTOR',
    'ST': 'ST',
    'JIT': 'PAN JIT',
    'PANJIE': 'PAN JIT',
    'THORN': 'THORN',
    'MDD': 'MDD',
    'DIODES': 'DIODES',
    'BORN': 'BORN',
    'RUILON': 'RUILON',
    'ONSEMI': 'onsemi',
    'SEMTECH': 'SEMTECH',
    'KUU': 'KUU',
    '永裕泰': 'KUU',
    'LRC': 'LRC',
    'CEL': 'CEL',
    'LGE': 'LGE',
    'ROHM': 'ROHM',
    'MCC': 'MCC',
    'ATMEL': 'ATMEL',
    'LINEAR': 'LINEAR',
    'AMS': 'AMS',
    'NXP': 'NXP',
    'SILERGY': 'SILERGY',
    'WCH': 'WCH',
    'PSEMI': 'PSEMI'
    }

num_need_fix = 0  # 统计需修的框数
for i_label, label_name in enumerate(tqdm(label_names, desc='Mapping parameters', unit='label')):  # 遍历每个标签文件
    # print(i_label, label_name)
    need_fix = False  # 标记该文件是否需要修
    with open(label_name, 'r', encoding='utf-8') as f:  # 读取标签
        label = json.load(f)
    img_name = label_name[:-5] + '.jpg'  # 对应图片名
    pil_img = Image.open(img_name)  # 打开图片（后续未直接使用）

    final_shapes = []  # 存放生成的新 shape
    for i_shape, shape in enumerate(
        tqdm(label['shapes'], desc=f'Shapes {os.path.basename(label_name)}', leave=False)
    ):  # 遍历每个框
        txt_bn = os.path.basename(img_name[:-4])+'_'+str(i_shape).zfill(len(str(len(label['shapes']))))+'.txt'  # 去编号的 txt 基名
        if txt_bn not in txt_bn_to_obn:  # 若缺失对应 OCR 文本
            print(f'{txt_bn} does not exists.\n')
            need_fix = True
            num_need_fix += 1
            rec_text = '?'  # 占位
        else:
            txt_obn = txt_bn_to_obn[txt_bn]  # 找到真实文件名
            with open(os.path.join(valid_ocr_dir, txt_obn)) as f:  # 读取 OCR 文本
                rec_text = convert_superscript_subscript(f.read())  # 转换上下标
                rec_text = rec_text.strip()  # 去除空白
                # rec_text = rec_text.replace('|', '\|')  # 预留转义
                rec_text = re.sub(r'\s*\n+\s*', '|', rec_text)  # 换行替换为分隔符
                rec_text = rec_text.replace('+-', '±')  # 修正常见符号
        
        if 'VENDOR NAME' in shape['label'].replace('VENDOR_NAME', 'VENDOR NAME') and len(shape['label'].replace('VENDOR NAME', '').replace('VENDOR_NAME', '').strip())>0:  # 供应商字段处理
            vendor_kw = [key for key in kw_to_vendor.keys() if key in shape['label'].upper()][0]  # 找到匹配关键字
            param_codes, rec_text = ['VENDOR NAME'], kw_to_vendor[vendor_kw]  # 统一供应商名
        elif 'P' in shape['label'] and '阴极' in shape['label']:  # 阴极特判
            param_codes, rec_text = ['P'], '阴极'
        else:
            param_codes = list(map(lambda x: x.strip(), shape['label']
                                   .replace('N，32', 'N')
                                   .replace('，', ',').replace('&', ',').split(',')))  # 常规参数拆分
        for param_code in param_codes:  # 逐个参数生成 shape
            final_shape = copy.deepcopy(shape)  # 复制 shape
            if param_code not in param_code_to_key:  # 未知参数码
                raise ValueError('invalid param code {} in {}\n shape {} \n rec_text {}'.format(param_code, label_name, shape, rec_text))
                # if param_code not in ['L1_min', 'L1_max', 'T_min', 'T_max']:
                #     aaa
                final_shape['label'] = param_code + '? ' + rec_text  
                need_fix = True
                num_need_fix += 1
            else:
                final_shape['label'] = param_code_to_key[param_code] + ', ' + rec_text   # 将参数码替换为中文名+识别值
            final_shapes.append(final_shape)  # 收集结果
    label['shapes'] = final_shapes  # 更新 shapes
    label['need_fix'] = need_fix  # 标记是否需修
    with open(os.path.join(output_dir, os.path.basename(label_name)), 'w', encoding='utf-8') as f:  # 写入 a2
        json.dump(label, f)
    shutil.copy(img_name, os.path.join(output_dir, os.path.basename(img_name)))  # 复制图片
print('Need to fix {} shapes.\n'.format(num_need_fix))  # 输出需修总数
    
 
input_dir = label_dir2  # 需修文件来源（a2）
output_dir = fixed_label_dir2  # 需修文件输出目录
os.makedirs(output_dir, exist_ok=True)  # 创建目录

label_names = glob.glob(os.path.join(input_dir, '*.json'))  # 枚举 a2 标签
for label_name in tqdm(label_names, desc='Collecting need-fix labels', unit='label'):  # 遍历
    need_fix = False
    with open(label_name, 'r', encoding='utf-8') as f:  # 读取标签
        label = json.load(f)
    if label['need_fix']:  # 如果需要修
        with open(os.path.join(output_dir, os.path.basename(label_name)), 'w', encoding='utf-8') as f:  # 写入 fixed 目录
            json.dump(label, f)
            img_name = label_name[:-5] + '.jpg'  # 对应图片
            shutil.copy(img_name, os.path.join(output_dir, os.path.basename(img_name)))  # 复制图片



fixed_label_names = glob.glob(os.path.join(fixed_label_dir2, '*.json'))  # 读取 fixed 目录标签
for label_name in tqdm(fixed_label_names, desc='Resetting fixed labels', unit='label'):  # 遍历
    with open(label_name, 'r', encoding='utf-8') as f:  # 读取标签
        label = json.load(f)
    label['need_fix'] = False  # 重置 need_fix 标记
    with open(label_name, 'w', encoding='utf-8') as f:  # 写回
        json.dump(label, f)
    shutil.copy(label_name, os.path.join(label_dir2, os.path.basename(label_name)))  # 同步回 a2
 
    
input_dir = label_dir2  # 布局匹配输入
layout_names = glob.glob(os.path.join(md_dir, '**', '*.json*'), recursive=True)  # 找到 md_dir 下的 json*
for layout_name in tqdm(layout_names, desc='Normalizing layout suffixes', unit='file'):  # 遍历布局文件
    os.rename(layout_name, '.'.join(layout_name.split('.')[:-1])+'.json')  # 统一后缀为 .json

label_names = glob.glob(os.path.join(input_dir, '*.json'))  # 枚举 a2 标签
for i_label, label_name in enumerate(tqdm(label_names, desc='Attaching layout categories', unit='label')):  # 遍历标签
    #print(i_label)
    with open(label_name, 'r', encoding='utf-8') as f:  # 读取标签
        label = json.load(f)
    width, height = label['imageWidth'], label['imageHeight']  # 图像宽高
    shape_rrects = np.array([np.array(shape['points']).reshape(-1) for shape in label['shapes']])  # 取所有框坐标
    if not len(shape_rrects):  # 无框则跳过
        print(f'{label_name} has no shapes')
        continue
    shape_rrects[:, [0, 2]], shape_rrects[:, [1, 3]] = shape_rrects[:, [0, 2]] / width, shape_rrects[:, [1, 3]] / height  # 归一化坐标

    page_id = '1'  # 默认页码
    pdf_basename = os.path.basename(label_name)[:-5] + '.pdf'  # PDF 基名
    layout_name = os.path.join(md_dir, pdf_basename, 'debug', f'{page_id}.json')  # 对应布局文件路径
    with open(layout_name, 'r', encoding='utf-8') as f:  # 读取布局检测结果
        layout_dets = json.load(f)
    layout_rrects = np.array([np.array(det['rrect']).reshape(-1) for det in layout_dets])  # 提取布局矩形
    
    x_min, y_min, x_max, y_max, area, valid = rects_inte_rects(shape_rrects, layout_rrects)  # 计算交集
    shape_att_layout_inds = np.argmax(area, axis=1)  # 选取交面积最大的布局框索引
    shape_cats = [layout_dets[shape_att_layout_ind]['category'] for shape_att_layout_ind in shape_att_layout_inds]  # 获取类别
    for i_shape, shape in enumerate(
        tqdm(label['shapes'], desc=f'Shapes {os.path.basename(label_name)}', leave=False)
    ):  # 回写描述
        shape['description'] = shape_cats[i_shape]
    with open(label_name, 'w', encoding='utf-8') as f:  # 保存标签
        json.dump(label, f)
    
