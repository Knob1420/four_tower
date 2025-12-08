# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 16:48:46 2025

@author: ZJ
"""

import openpyxl
import re, json
import numpy as np
import pyparsing as pp
from collections import Counter
from openpyxl.styles import PatternFill
import os
import pandas as pd
import io, re
import numpy as np
import os, re, glob, io, copy
import pandas as pd
import numpy as np
from collections import Counter
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter
import pyparsing as pp
from rapidfuzz import fuzz
from collections import Counter


def create_tokenizer():
    # ==========================================
    # 1. 基础组件
    # ==========================================
    separators = pp.oneOf("/ : , ~ [ ] ( ) 【 】 - . 、 & * # ☐").set_name("分隔符")
    
    # 【原始数值】 (用于给 val_length 等组合规则使用，不带断言，因为后面可能紧跟单位)
    raw_number_pattern = r'[+-]?(\d{1,3}(,\d{3})+|\d*\.\d+|\d+)'
    raw_number = pp.Regex(raw_number_pattern).set_name("原始数值")

    # ==========================================
    # 2. 单位定义
    # ==========================================
    # 定义一个边界guard：匹配结束后的下一个字符不能是字母
    unit_boundary = pp.NotAny(pp.Char(pp.alphas))
    length_strs = "mm cm m inch in mil ft"
    length_unit_atom = (pp.oneOf(length_strs, caseless=True) + unit_boundary).set_name("长度单位")

    elec_units_list = [
        "kV", "mV", "uV", "μV", "V", 
        "pF", "nF", "uF", "μF", "mF", "F",
        "MΩ", "kΩ", "mΩ", "Ω", "Mohm", "kOhm", "Ohm",
        "uH", "μH", "nH", "mH", "H",
        "GHz", "MHz", "kHz", "Hz",
        "kA", "mA", "uA", "μA", "A",
        "°C", "°F", "K", "°",
        "KW", "mW", "W",
        "%", "dB", "dBm", "ppm"
    ]
    elec_unit_atom = pp.oneOf(elec_units_list, caseless=False).set_name("非长度单位")

    # ==========================================
    # 3. 核心概念定义
    # ==========================================

    # 【标号】
    lpar = pp.Literal('(') | pp.Literal('（')
    rpar = pp.Literal(')') | pp.Literal('）')
    # label_atom = (lpar + pp.Word(pp.nums) + rpar).set_parse_action(lambda t: ("标号", "".join(t)))
    # 使用正则 \d{1,2} 限制数字长度。如果是 (123)，此处匹配 12 后遇到 3，无法匹配 rpar，会导致整体匹配失败
    label_atom = (lpar + pp.Regex(r'\d{1,2}') + rpar).set_parse_action(lambda t: ("标号", "".join(t)))

    # 【中文短语】
    chinese_phrase = pp.Regex(r'[\u4e00-\u9fa5]+').set_parse_action(lambda t: ("中文短语", t[0]))

    # 【数值组合】    
    val_length = (raw_number + pp.Optional(pp.White()) + length_unit_atom).set_parse_action(lambda t: ("长度数值", "".join(t)))
    val_elec = (raw_number + pp.Optional(pp.White()) + elec_unit_atom).set_parse_action(lambda t: ("非长度数值", "".join(t)))
    tolerance = (pp.Literal('±') + pp.Optional(pp.White()) + raw_number + pp.Optional(pp.Literal('%'))).set_parse_action(lambda t: ("公差", "".join(t)))
    
    # 【变量】
    # 逻辑说明：
    # 1. 前置断言：前面不能是字母
    # 2. 分组匹配：
    #    - 情况A: 2个字母(含希腊) + 0-1个数字 (如 Ta, Vf1) -> 拒绝 Vf12
    #    - 情况B: 1个字母(含希腊) + 0-2个数字 (如 V, C1, R12)
    # 3. 后置断言：后面不能是字母或数字
    char_set = r'[a-zA-Z\u0370-\u03ff]' # 字母+希腊字符集
    variable_regex = (
        r'(?<!' + char_set + r')'            # 左断言
        r'(?:'                               # 非捕获分组开始
        + char_set + r'{2}\d{0,1}'           # 情况A：2字母 + 0-1数字
        r'|'                                 # 或
        + char_set + r'{1}\d{0,2}'           # 情况B：1字母 + 0-2数字
        r')'                                 # 分组结束
        r'(?!' + char_set + r'|[0-9])'       # 右断言：后面不能连着字母或数字
    )
    variable_atom = pp.Regex(variable_regex).set_parse_action(lambda t: ("变量", t[0]))
    # variable_regex = r'(?<![a-zA-Z])[a-zA-Z]{1,2}\d{0,2}(?![a-zA-Z0-9])'
    # # 开头断言：前面不能是字母(含希腊)， 主体：1-2个字母(含希腊)， 数字：0-2个数字，结尾断言：后面不能是字母(含希腊)或数字
    # variable_regex = r'(?<![a-zA-Z\u0370-\u03ff])[a-zA-Z\u0370-\u03ff]{1,2}\d{0,2}(?![a-zA-Z0-9\u0370-\u03ff])'
    # variable_atom = pp.Regex(variable_regex).set_parse_action(lambda t: ("变量", t[0]))

    # ==========================================
    # 英文单词
    # ==========================================
    # 使用正则 (?![0-9]) 断言：单词后面【紧邻】的字符不能是数字
    # "Class 9" -> 'Class' 后面是空格，空格不是数字 -> 匹配成功
    # "DIFEF9"  -> 'DIFEF' 后面是9，是数字 -> 匹配失败 (交给 spec_code)
    english_word = pp.Regex(r'[a-zA-Z]+(?![a-zA-Z0-9])').set_parse_action(lambda t: ("英文单词", t[0]))
    
    # ==========================================
    # 纯数值
    # ==========================================
    # 使用正则 (?![a-zA-Z]) 断言：数字后面【紧邻】的字符不能是字母
    # "0.9 l"  -> '0.9' 后面是空格，空格不是字母 -> 匹配成功
    # "100L"   -> '100' 后面是L，L是字母 -> 匹配失败 (交给 spec_code)
    def identify_number_type(t):
        val = t[0]
        return ("小数" if '.' in val else "整数", val)
    
    # 拼接正则：原始数字正则 + 负向断言
    pure_number_regex = raw_number_pattern + r'(?![a-zA-Z])'
    pure_number = pp.Regex(pure_number_regex).set_parse_action(identify_number_type)

    # 【规格代码】(兜底)
    spec_code = pp.Regex(r'[a-zA-Z0-9]+').set_parse_action(lambda t: ("规格代码", t[0]))

    separators.set_parse_action(lambda t: ("分隔符", t[0]))
    unknown_atom = pp.Regex(r'.').set_parse_action(lambda t: ("未知", t[0]))

    # ==========================================
    # 4. 优先级组装
    # ==========================================
    tokenizer = (
        label_atom     | 
        tolerance      | 
        val_length     | 
        val_elec       | 
        variable_atom  | 
        chinese_phrase | 
        english_word   | 
        pure_number    | 
        spec_code      | 
        separators     | 
        unknown_atom    
    )
    
    return tokenizer


COLOR_MAP = {
    "model": "FF9999",   # 红色
    "symbol": "FFCC99",  # 橙色
    "range": "FFFF99",   # 黄色
    "unit": "99CCFF",    # 蓝色
    "numeric": "CCFFCC", # 绿色
}
UNIT_KEYWORDS = {'mm', 'inch',  'inches', 'millimeters', 'millimeter', '毫米', '英寸'}
RANGE_KEYWORDS = {'max', 'min', 'typ', 'nom', 'typical', 'maximum', 'minimum', 'nominal', 
                  '最大', '最小', '典型', '最大值', '最小值', '典型值'}
# SYMBOL_KEYWORDS = {'长', '长度', '宽', '宽度', '端头宽度', '高度', 'aaa', 'bbb', 'ccc'
                   # '符号', 'symbol', 'length', 'width', 'l', 'w'}
MODEL_KEYWORDS = {} #{'code', 'eia', 'size', 'part'}


def check_cell_type(text, tokenizer, symbol_kws = {}):
    """
    判断单个单元格属于哪种潜在类型
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    
    text_lower = text.lower()
    cleaned_text = text_lower.strip('.:()[]-_ ')
    type_val = ''
    # print(text)
    parsed_cats, parsed_segs = map(lambda x: np.array(x, object), list(zip(*[parse_res[0] for (parse_res, s, e) in tokenizer.scan_string(text)]))) if len(text) else ([], [])
    
    # 1. 变量: 字母+数字, 长度<=3, 至少一个字母
    has_var = list(filter(lambda x: x[0].lower() not in UNIT_KEYWORDS | RANGE_KEYWORDS and x[1] not in ['分隔符', '标号'], zip(parsed_segs, parsed_cats)))
    has_var_or_symbol = [(x[0], '符号') if x[0] in symbol_kws else x for x in has_var] #[(x[0], '符号') if re.sub(r'\d+', '', x[0]).lower() in symbol_kws else x for x in has_var]
    is_var_or_symbol = len(has_var_or_symbol) <= 4 and np.sum([x[1] in ['符号', '变量'] for x in has_var_or_symbol]) / (len(has_var_or_symbol) + 1e-6) > 0.49
    is_symbol = is_var_or_symbol and np.sum([x[1] in ['符号'] for x in has_var_or_symbol]) / (len(has_var_or_symbol) + 1e-6) > 0
    is_var = is_var_or_symbol and not is_symbol
    # is_symbol = bool(re.fullmatch(r'[a-zA-Z0-9]{1,3}', cleaned_text)) and bool(re.search(r'[a-zA-Z]', cleaned_text))
    if is_symbol: type_val = Counter(x for x in list(map(lambda x: x, parsed_segs)) if x in symbol_kws).most_common()[0][0] #  re.sub(r'\d+', '', x).lower()
    if is_var: type_val = Counter(x[0] for x in has_var if x[1] in ['变量']).most_common()[0][0]
    
    # 2. 单位
    has_unit = list(filter(lambda x: x[0].lower() not in [
        'dimension', 'dimensions', 'in', 'unit', '尺寸', '测量单位'
        ] and x[1] not in ['分隔符', '标号'], zip(parsed_segs, parsed_cats)))
    # is_unit = len(has_unit)>0 and all([x[0].lower() in UNIT_KEYWORDS for x in has_unit])
    is_unit = len(has_unit) <= 3 and np.sum([x[0].lower() in UNIT_KEYWORDS for x in has_unit]) / (len(has_unit) + 1e-6) > 0.49
    if is_unit: type_val = Counter(x for x in list(map(lambda x: x.lower(), parsed_segs)) if x in UNIT_KEYWORDS).most_common()[0][0]

    # 3. 范围
    has_range = list(filter(lambda x: x[1] not in ['分隔符', '标号'], zip(parsed_segs, parsed_cats)))
    is_range = len(has_range)>0 and all([x[0].lower() in RANGE_KEYWORDS for x in has_range])
    # is_range = any([kw in text_lower for kw in RANGE_KEYWORDS])
    if is_range: type_val = Counter(x for x in list(map(lambda x: x.lower(), parsed_segs)) if x in RANGE_KEYWORDS).most_common()[0][0]

    # 4. 型号
    has_model = list(filter(lambda x: x[1] not in ['分隔符', '标号'], zip(parsed_segs, parsed_cats)))
    # has_model = [(x[0], '规格代码整数') if x[1] in ['整数'] and len(x[0]) in [3, 4, 5, 6] else x for x in has_model]
    is_model = len(has_model) <= 3 and np.sum([x[0].lower() in MODEL_KEYWORDS or x[1] in ['规格代码', '规格代码整数'] for x in has_model]) / (len(has_model) + 1e-6) > 0.49
    # is_model = bool(re.search(r'\d', text)) and bool(re.fullmatch(r'[a-zA-Z0-9]+', text)) and len(text) > 3
    
    # 5. 数值型
    has_numeric = list(filter(lambda x: x[0].lower() not in UNIT_KEYWORDS | RANGE_KEYWORDS | {'bsc', 'ref'}
                              and x[1] not in ['分隔符', '标号'], zip(parsed_segs, parsed_cats)))
    is_numeric = np.sum([x[1] in ['小数', '整数', '公差', '长度数值', '非长度数值'] for x in has_numeric]) / (len(has_numeric) + 1e-6) > 0.59
    # is_numeric = parse_value(text_lower.replace('basic', ''), grammar) is not None

    # 6. 噪声
    unique_ratio = len(set(cleaned_text)) / (len(cleaned_text)+1e-6)
    is_garbage = True if unique_ratio < 0.2 and not any(c.isalnum() for c in cleaned_text) else False
    
    cell_types = ['garbage', 'unit', 'range', 'symbol', 'var', 'model', 'numeric', 'other']
    cell_type = cell_types[np.where([is_garbage, is_unit, is_range, is_symbol, is_var, is_model, is_numeric, True])[0][0]]
    
    compressed = [x[0] for x in zip(parsed_segs, parsed_cats) if x[1] not in ['分隔符', '标号']]
    if cell_type in ['symbol']:
        compressed = ' '.join([cell_type] + compressed)
    elif cell_type in ['numeric', 'model']:
        compressed = ' '.join([cell_type] + compressed[:1])
    elif cell_type in ['garbage']:
        compressed = ''
    else:
        compressed = ' '.join(compressed[:5])
    return f'{cell_type}:{type_val}:{compressed}'


def process_excel_compression(input_path, output_path):
    print(f"开始处理: {input_path}")
     
    # 1. 初始化 Tokenizer
    tokenizer = create_tokenizer()
    
    # 2. 加载 Excel
    # 注意：这里不能用 data_only=True，因为我们要保留原始样式并修改内容，
    # 但如果原表有公式，建议先转为纯值。通常标注数据都是纯值。
    wb = openpyxl.load_workbook(input_path)
    sheet = wb.active
    
    # 3. 遍历所有单元格
    # 使用 iter_rows 比较节省内存
    for row in sheet.iter_rows():
        for cell in row:
            original_val = cell.value
            
            if original_val is None:
                continue
            
            original_str = str(original_val)
            
            # 跳过特殊行（文件名行、图例行）
            # 简单的判断逻辑，防止把文件名也变成 numeric【xxx】
            if ".html" in original_str:
                json_name = original_str.replace('.html', '.json')
                with open(json_name, 'r', encoding='utf-8') as f:
                    label = json.load(f)
                symbol_kws = label['symbols'] if 'symbols' in label else {}
                continue
                        
            if "配色图例" in original_str or "预测图例" in original_str:
                continue
            
            # 获取压缩值
            cell_type, type_val, compressed = check_cell_type(original_str, tokenizer, symbol_kws=symbol_kws).split(':')
            
            # 构造新格式：压缩值【原值】
            # 例如: numeric【12.5】 或 L【L】
            new_val = f"{compressed}"
            
            # 更新单元格
            cell.value = new_val
            
    # 4. 保存
    wb.save(output_path)
    print(f"处理完成！已保存至: {output_path}")

# ==========================================
# 执行入口
# ==========================================
if __name__ == '__main__':
    
    input_path = "labels/tapas_QFN_1127/tapas_pred_QFN_1127.xlsx"#"labels/tapas_QFP_SC_1127/annotated_pkg_tables_fixed_8500.xlsx" # 你的原始文件
    output_path = "labels/tapas_QFN_1127/QFN_1127_compressed.xlsx" #"labels/tapas_QFP_SC_1127/annotated_pkg_tables_fixed_8500_compressed.xlsx" # 输出文件
    
    if os.path.exists(input_path):
        process_excel_compression(input_path, output_path)
    else:
        print(f"找不到文件: {input_path}")