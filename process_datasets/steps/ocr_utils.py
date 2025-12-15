# -*- coding: utf-8 -*-
"""
Created on Mon Aug 19 09:22:48 2024

@author: ZJ
"""
import os, cv2, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import piexif


class Painter(object):
    def __init__(self): 
        self.figs = {}
        self.works = {}
    
    def create(self, name, img):
        if isinstance(img, str):
            img = Image.open(img)
        self.figs[name] = img.copy()
        self.works[name] = ImageDraw.Draw(self.figs[name])
        
    def rectangle(self, name, box, color='green', width=1):
        if isinstance(box, np.ndarray):
            box = box.reshape(-1).tolist()
        if len(box) == 8:
            xmin, ymin, xmax, ymax = box[0], box[1], box[4], box[5]
        else: 
            xmin, ymin, xmax, ymax = box
        if xmin < xmax and ymin < ymax:
            self.works[name].rectangle([(xmin, ymin), (xmax, ymax)], outline=color, width=width)
            
    def polygon(self, name, poly, color='red', width=1):
        self.works[name].polygon(list(poly), outline=color, width=width)
        
    def text(self, name, pos, s, color='blue', font_size=5):
        x, y = pos
        font_path = 'simhei.ttf'
        font = ImageFont.truetype(font_path, font_size, encoding="utf-8")
        self.works[name].text((x, y), s, fill=color, font=font)
        
    def save(self, name, output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.figs[name].save(output_path)
        temp = self.figs.pop(name)
        temp = self.works.pop(name)


def enlarge_rects(rects, dw=-0.2, dh=-0.2):
    w = rects[:, 2] - rects[:, 0]
    h = rects[:, 3] - rects[:, 1]
    dw1 = w * dw / 2 
    dh1 = h * dh / 2
    enlarged_rects = np.array(rects, float)
    enlarged_rects[:, 0] -=  dw1
    enlarged_rects[:, 1] -= dh1
    enlarged_rects[:, 2] += dw1
    enlarged_rects[:, 3] += dh1
    return enlarged_rects
  
  
def rects_to_boxes(rects):
    xmin, ymin, xmax, ymax = rects[:, 0], rects[:, 1], rects[:, 2], rects[:, 3]
    boxes = np.vstack([xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax]).T
    return boxes


def boxes_to_rects(boxes):
    xmin = boxes[:, [0, 2, 4, 6]][np.arange(boxes.shape[0]).tolist(), np.argmin(boxes[:, [0, 2, 4, 6]], axis=1)]
    xmax = boxes[:, [0, 2, 4, 6]][np.arange(boxes.shape[0]).tolist(), np.argmax(boxes[:, [0, 2, 4, 6]], axis=1)]
    ymin = boxes[:, [1, 3, 5, 7]][np.arange(boxes.shape[0]).tolist(), np.argmin(boxes[:, [1, 3, 5, 7]], axis=1)]
    ymax = boxes[:, [1, 3, 5, 7]][np.arange(boxes.shape[0]).tolist(), np.argmax(boxes[:, [1, 3, 5, 7]], axis=1)]
    rects = np.array([xmin, ymin, xmax, ymax]).transpose()
    return rects
   
    
def points_in_rects(rects, pts):
    xmin = rects[:, 0][:, np.newaxis]
    ymin = rects[:, 1][:, np.newaxis]
    xmax = rects[:, 2][:, np.newaxis]
    ymax = rects[:, 3][:, np.newaxis]
    x = pts[:, 0][np.newaxis, :]
    y = pts[:, 1][np.newaxis, :]
    inside_x = (x >= xmin) & (x <= xmax)
    inside_y = (y >= ymin) & (y <= ymax)
    inside = inside_x & inside_y
    return inside.T 


def rects_inte_rects(rects1, rects2, return_valid=True):
    x_min = np.maximum(rects1[:, 0, np.newaxis], rects2[:, 0])
    y_min = np.maximum(rects1[:, 1, np.newaxis], rects2[:, 1])
    x_max = np.minimum(rects1[:, 2, np.newaxis], rects2[:, 2])
    y_max = np.minimum(rects1[:, 3, np.newaxis], rects2[:, 3])
    valid = (x_min < x_max) & (y_min < y_max)
    width = x_max - x_min
    height = y_max - y_min
    area = height * width
    if return_valid:
        x_min = np.where(valid, x_min, np.nan)
        y_min = np.where(valid, y_min, np.nan)
        x_max = np.where(valid, x_max, np.nan)
        y_max = np.where(valid, y_max, np.nan)
        area = np.where(valid, area, 0)
    return x_min, y_min, x_max, y_max, area, valid


def rects_area(rects):
    width = rects[..., 2] - rects[..., 0]
    height = rects[..., 3] - rects[..., 1]
    area = width * height 
    return area


def rects_union_rects(rects1, rects2):
    rects1_union_rects2_rects_xmin = np.minimum(rects1[:, 0][:, np.newaxis], rects2[:, 0][np.newaxis, :])
    rects1_union_rects2_rects_xmax = np.maximum(rects1[:, 2][:, np.newaxis], rects2[:, 2][np.newaxis, :])
    rects1_union_rects2_rects_ymin = np.minimum(rects1[:, 1][:, np.newaxis], rects2[:, 1][np.newaxis, :])
    rects1_union_rects2_rects_ymax = np.maximum(rects1[:, 3][:, np.newaxis], rects2[:, 3][np.newaxis, :])
    rects1_union_rects2_rects_area = (rects1_union_rects2_rects_xmax - rects1_union_rects2_rects_xmin) * (rects1_union_rects2_rects_ymax - rects1_union_rects2_rects_ymin)
    return rects1_union_rects2_rects_xmin, rects1_union_rects2_rects_ymin, rects1_union_rects2_rects_xmax, rects1_union_rects2_rects_ymax, \
        rects1_union_rects2_rects_area
  

def rects_to_rect(rects):
    xmin, ymin, xmax, ymax = np.min(rects[:, 0]), np.min(rects[:, 1]), np.max(rects[:, 2]), np.max(rects[:, 3])
    rect = np.array([xmin, ymin, xmax, ymax])
    return rect


def rotate_boxes(boxes, image_size, k):
    """
    将边界框（bounding boxes）随图像逆时针旋转 90, 180, 或 270 度。
    Args:
        bboxes (np.ndarray): 一个形状为 (N, 8) 的 NumPy 数组，
                             其中 N 是边界框的数量。每一行代表一个四边形边界框的
                             4个角点坐标 (x1, y1, x2, y2, x3, y3, x4, y4)。
        image_size (tuple): 一个包含 (width, height) 的元组，代表原始图像的尺寸。
        k (int): 旋转象限的次数。必须是 1, 2, 或 3。
                 - k=1: 逆时针旋转 90 度
                 - k=2: 逆时针旋转 180 度
                 - k=3: 逆时针旋转 270 度
    Returns:
        np.ndarray: 一个形状为 (N, 8) 的 NumPy 数组，包含了旋转后的新边界框坐标。
    """
    if k not in [1, 2, 3]:
        raise ValueError("k 的值必须是 1, 2, 或 3")

    img_w, img_h = image_size
    points = boxes.reshape(-1, 2)
    x = points[:, 0]
    y = points[:, 1]
    if k == 1:  # 逆时针旋转 90 度
        # 新图像尺寸: (h, w)
        # 变换: x_new = y, y_new = h - x
        new_x = y
        new_y = img_w - x
    elif k == 2:  # 逆时针旋转 180 度
        # 新图像尺寸: (w, h)
        # 变换: x_new = w - x, y_new = h - y
        new_x = img_w - x
        new_y = img_h - y
    else:  # k == 3, 逆时针旋转 270 度
        # 新图像尺寸: (h, w)
        # 变换: x_new = w - y, y_new = x
        new_x = img_h - y
        new_y = x
    rotated_points = np.stack((new_x, new_y), axis=1).reshape(-1, 4, 2)
    if k == 1:
       # 新顺序: 原TR(P1), 原BR(P2), 原BL(P3), 原TL(P0)
       order = [1, 2, 3, 0]
    elif k == 2:
       # 新顺序: 原BR(P2), 原BL(P3), 原TL(P0), 原TR(P1)
       order = [2, 3, 0, 1]
    else:  # k == 3
       # 新顺序: 原BL(P3), 原TL(P0), 原TR(P1), 原BR(P2)
       order = [3, 0, 1, 2]
    ordered_points = rotated_points[:, order, :]
    rotated_boxes = ordered_points.reshape(-1, 8) 
    return rotated_boxes


def split_interval_excluding(a, intervals):
    intervals = np.array(intervals)
    intervals = intervals[np.argsort(intervals[:, 0])]
    a_start, a_end = a
    starts = intervals[:, 0]
    ends = intervals[:, 1]
    valid_starts = np.clip(starts, a_start, a_end)
    valid_ends = np.clip(ends, a_start, a_end)
    split_points = np.unique(np.hstack(([a_start], valid_starts, valid_ends, [a_end])))
    split_intervals = np.column_stack((split_points[:-1], split_points[1:]))
    mask = np.ones(len(split_intervals), dtype=bool)
    for start, end in zip(valid_starts, valid_ends):
        mask &= (split_intervals[:, 1] <= start) | (split_intervals[:, 0] >= end)
    result = split_intervals[mask] 
    return result


def get_cropped_image(img, points):
    assert len(points) == 4, "shape of points must be 4*2"
    img_crop_width = int(
        max(
            np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3])
        )
    )
    img_crop_height = int(
        max(
            np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2])
        )
    )
    pts_std = np.float32(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    )
    M = cv2.getPerspectiveTransform(points, pts_std)
    dst_img = cv2.warpPerspective(
        img,
        M,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    dst_img = np.clip(dst_img, 0.0, 255.0).astype(np.uint8)
    return dst_img


def pad_img(image, margin = 20):   
    height, width = image.shape[:2] 
    white_height, white_width = height + margin * 2, width + margin * 2
    white_image = np.ones((white_height, white_width, 3), dtype=np.uint8) * 255
    white_image[margin:(margin+height), margin:(margin+width)] = image
    return white_image


def resize_and_pad_img(image, max_side_len = 1024, max_side_margin = 20):   
    height, width = image.shape[:2] 
    ratio = height / width if height < width else width / height
    min_side_len = int(ratio * max_side_len)
    min_side_margin = int(ratio * max_side_margin)
    max_side_resized, min_side_resized = max_side_len - 2 * max_side_margin, min_side_len - 2 * min_side_margin
    new_height, new_width = (max_side_resized, min_side_resized) if width < height else (min_side_resized, max_side_resized)
    white_height, white_width = (max_side_len, min_side_len) if width < height else (min_side_len, max_side_len)
    margin_height, margin_width = (max_side_margin, min_side_margin) if width < height else (min_side_margin, max_side_margin)
    resized_image = cv2.resize(image, (new_width, new_height))
    white_image = np.ones((white_height, white_width, 3), dtype=np.uint8) * 255
    white_image[margin_height:(margin_height+new_height), margin_width:(margin_width+new_width)] = resized_image
    return white_image
    

def clean_text(text):
    text = re.sub(r'(?<! ) (?! )', '', text)
    text = re.sub(r'[ ]+', ' ', text)   
    text = re.sub(r'[ ]?\n{2,}[ ]?', '\n\n', text)
    return text.strip() 


def extend_lists(ll):
    l = [e for l in ll for e in l]
    return l


def invert_index_by_value(list_of_lists):
    # 记录每个值对应的行号
    row_indices = np.repeat(np.arange(len(list_of_lists)), [len(lst) for lst in list_of_lists])
    # 展平所有的值
    all_values = np.concatenate(list_of_lists)
    
    # 对值进行排序，并同时排序行号
    sorted_order = np.argsort(all_values)
    sorted_values = all_values[sorted_order]
    sorted_row_indices = row_indices[sorted_order]
    
    # 找到每个唯一值的起始索引和计数
    unique_values, counts = np.unique(sorted_values, return_counts=True)
    
    # 计算拆分点
    split_indices = np.cumsum(counts)[:-1]
    
    # 根据拆分点拆分行号数组
    inverted = np.split(sorted_row_indices, split_indices)
    
    # 将结果转换为列表格式（如果需要）
    inverted_list = [list(group) for group in inverted]
    
    return inverted_list


def filter_cliques(cliques, node_range):
    # Convert cliques to a padded NumPy array
    max_clique_size = max(len(clique) for clique in cliques)
    cliques_padded = np.array([clique + [-1]*(max_clique_size - len(clique)) for clique in cliques])

    # Identify cliques containing all nodes in the node range
    node_range_array = np.array(node_range)
    # contains_all_nodes = np.all(np.isin(cliques_padded, node_range_array), axis=1)

    # Shrink cliques based on node range
    is_in_node_range = np.isin(cliques_padded, node_range_array)
    # cliques_shrunk = np.where(
    #     contains_all_nodes[:, np.newaxis],
    #     cliques_padded,
    #     np.where(is_in_node_range, cliques_padded, -1)
    # )
    cliques_shrunk = np.where(is_in_node_range, cliques_padded, -1)
    
    # Create the indicator matrix
    num_cliques, _ = cliques_shrunk.shape
    max_node = cliques_padded.max()
    num_nodes = max_node + 1  # Assuming node indices start at 0

    indicator_matrix = np.zeros((num_cliques, num_nodes), dtype=int)
    clique_indices = np.repeat(np.arange(num_cliques), cliques_shrunk.shape[1])
    node_indices = cliques_shrunk.flatten()
    valid_mask = node_indices != -1
    indicator_matrix[clique_indices[valid_mask], node_indices[valid_mask]] = 1

    # Identify maximal cliques
    is_subset = np.all(
        indicator_matrix[:, np.newaxis, :] <= indicator_matrix[np.newaxis, :, :],
        axis=2
    )
    is_dup = np.all(
        indicator_matrix[:, np.newaxis, :] == indicator_matrix[np.newaxis, :, :],
        axis=2
    )
    is_subset = is_subset * (~is_dup)   
    is_dup[np.triu_indices(num_cliques)] = False
    is_maximal = ~np.any(is_subset + is_dup, axis=1)
    maximal_clique_indices = np.where(is_maximal)[0]

    # Extract maximal cliques
    maximal_cliques = [clique[clique>=0].tolist() for clique in cliques_shrunk[maximal_clique_indices]]
    return maximal_cliques, maximal_clique_indices


def drop_dup(list_of_lists):
    llen = [len(l) for l in list_of_lists]
    arr = np.hstack(list_of_lists)
    arr_new = -np.ones(len(arr), int)
    idx = np.sort(np.unique(arr, return_index=True)[1])
    arr_u = arr[idx]
    arr_new[idx] = arr_u
    lil_new = [a[a>0].tolist() for a in np.split(arr_new, np.cumsum(llen)[:-1])]
    return lil_new, arr_u


def distance(box_1, box_2):
    x1, y1, x2, y2 = box_1
    x3, y3, x4, y4 = box_2
    dis = abs(x3 - x1) + abs(y3 - y1) + abs(x4 - x2) + abs(y4 - y2)
    dis_2 = abs(x3 - x1) + abs(y3 - y1)
    dis_3 = abs(x4 - x2) + abs(y4 - y2)
    return dis + min(dis_2, dis_3)


def compute_iou(rec1, rec2):
    """
    computing IoU
    :param rec1: (y0, x0, y1, x1), which reflects
            (top, left, bottom, right)
    :param rec2: (y0, x0, y1, x1)
    :return: scala value of IoU
    """
    # computing area of each rectangles
    S_rec1 = (rec1[2] - rec1[0]) * (rec1[3] - rec1[1])
    S_rec2 = (rec2[2] - rec2[0]) * (rec2[3] - rec2[1])

    # computing the sum_area
    sum_area = S_rec1 + S_rec2

    # find the each edge of intersect rectangle
    left_line = max(rec1[1], rec2[1])
    right_line = min(rec1[3], rec2[3])
    top_line = max(rec1[0], rec2[0])
    bottom_line = min(rec1[2], rec2[2])

    # judge if there is an intersect
    if left_line >= right_line or top_line >= bottom_line:
        return 0.0

    intersect = (right_line - left_line) * (bottom_line - top_line)
    return (intersect / (sum_area - intersect)) * 1.0


class TableMatch:
    def __init__(self, filter_ocr_result=True, use_master=False):
        self.filter_ocr_result = filter_ocr_result
        self.use_master = use_master

    def __call__(self, pred_structures, cell_bboxes, dt_boxes, rec_res):
        if self.filter_ocr_result:
            dt_boxes, rec_res = self._filter_ocr_result(cell_bboxes, dt_boxes, rec_res)
        matched_index = self.match_result(dt_boxes, cell_bboxes)
        pred_html, pred = self.get_pred_html(pred_structures, matched_index, rec_res)
        return pred_html, matched_index

    def match_result(self, dt_boxes, cell_bboxes, min_iou=0.1**8):
        matched = {}
        for i, gt_box in enumerate(dt_boxes):
            distances = []
            for j, pred_box in enumerate(cell_bboxes):
                if len(pred_box) == 8:
                    pred_box = [
                        np.min(pred_box[0::2]),
                        np.min(pred_box[1::2]),
                        np.max(pred_box[0::2]),
                        np.max(pred_box[1::2]),
                    ]
                distances.append(
                    (distance(gt_box, pred_box), 1.0 - compute_iou(gt_box, pred_box))
                )  # compute iou and l1 distance
            sorted_distances = distances.copy()
            # select det box by iou and l1 distance
            sorted_distances = sorted(
                sorted_distances, key=lambda item: (item[1], item[0])
            )
            # must > min_iou
            if sorted_distances[0][1] >= 1 - min_iou:
                continue

            if distances.index(sorted_distances[0]) not in matched:
                matched[distances.index(sorted_distances[0])] = [i]
            else:
                matched[distances.index(sorted_distances[0])].append(i)
        return matched

    def get_pred_html(self, pred_structures, matched_index, ocr_contents):
        end_html = []
        td_index = 0
        for tag in pred_structures:
            if "</td>" not in tag:
                end_html.append(tag)
                continue

            if "<td></td>" == tag:
                end_html.extend("<td>")

            if td_index in matched_index.keys():
                b_with = False
                if (
                    "<b>" in ocr_contents[matched_index[td_index][0]]
                    and len(matched_index[td_index]) > 1
                ):
                    b_with = True
                    end_html.extend("<b>")

                for i, td_index_index in enumerate(matched_index[td_index]):
                    content = ocr_contents[td_index_index][0]
                    if len(matched_index[td_index]) > 1:
                        if len(content) == 0:
                            continue

                        if content[0] == " ":
                            content = content[1:]

                        if "<b>" in content:
                            content = content[3:]

                        if "</b>" in content:
                            content = content[:-4]

                        if len(content) == 0:
                            continue

                        if i != len(matched_index[td_index]) - 1 and " " != content[-1]:
                            content += " "
                    end_html.extend(content)

                if b_with:
                    end_html.extend("</b>")

            if "<td></td>" == tag:
                end_html.append("</td>")
            else:
                end_html.append(tag)

            td_index += 1

        # Filter <thead></thead><tbody></tbody> elements
        filter_elements = ["<thead>", "</thead>", "<tbody>", "</tbody>"]
        end_html = [v for v in end_html if v not in filter_elements]
        return "".join(end_html), end_html

    def decode_logic_points(self, pred_structures):
        logic_points = []
        current_row = 0
        current_col = 0
        max_rows = 0
        max_cols = 0
        occupied_cells = {}  # 用于记录已经被占用的单元格

        def is_occupied(row, col):
            return (row, col) in occupied_cells

        def mark_occupied(row, col, rowspan, colspan):
            for r in range(row, row + rowspan):
                for c in range(col, col + colspan):
                    occupied_cells[(r, c)] = True

        i = 0
        while i < len(pred_structures):
            token = pred_structures[i]

            if token == "<tr>":
                current_col = 0  # 每次遇到 <tr> 时，重置当前列号
            elif token == "</tr>":
                current_row += 1  # 行结束，行号增加
            elif token.startswith("<td"):
                colspan = 1
                rowspan = 1
                j = i
                if token != "<td></td>":
                    j += 1
                    # 提取 colspan 和 rowspan 属性
                    while j < len(pred_structures) and not pred_structures[
                        j
                    ].startswith(">"):
                        if "colspan=" in pred_structures[j]:
                            colspan = int(pred_structures[j].split("=")[1].strip("\"'"))
                        elif "rowspan=" in pred_structures[j]:
                            rowspan = int(pred_structures[j].split("=")[1].strip("\"'"))
                        j += 1

                # 跳过已经处理过的属性 token
                i = j

                # 找到下一个未被占用的列
                while is_occupied(current_row, current_col):
                    current_col += 1

                # 计算逻辑坐标
                r_start = current_row
                r_end = current_row + rowspan - 1
                col_start = current_col
                col_end = current_col + colspan - 1

                # 记录逻辑坐标
                logic_points.append([r_start, r_end, col_start, col_end])

                # 标记占用的单元格
                mark_occupied(r_start, col_start, rowspan, colspan)

                # 更新当前列号
                current_col += colspan

                # 更新最大行数和列数
                max_rows = max(max_rows, r_end + 1)
                max_cols = max(max_cols, col_end + 1)

            i += 1

        return logic_points

    def _filter_ocr_result(self, cell_bboxes, dt_boxes, rec_res):
        y1 = cell_bboxes[:, 1::2].min()
        new_dt_boxes = []
        new_rec_res = []

        for box, rec in zip(dt_boxes, rec_res):
            if np.max(box[1::2]) < y1:
                continue
            new_dt_boxes.append(box)
            new_rec_res.append(rec)
        return new_dt_boxes, new_rec_res
    
    
def get_boxes_recs(ocr_result, h, w):
    dt_boxes, rec_res, scores = list(zip(*ocr_result))
    rec_res = list(zip(rec_res, scores))
    r_boxes = []
    for box in dt_boxes:
        box = np.array(box)
        x_min = max(0, box[:, 0].min() - 1)
        x_max = min(w, box[:, 0].max() + 1)
        y_min = max(0, box[:, 1].min() - 1)
        y_max = min(h, box[:, 1].max() + 1)
        box = [x_min, y_min, x_max, y_max]
        r_boxes.append(box)
    dt_boxes = np.array(r_boxes)
    return dt_boxes, rec_res


def save_text_to_image(pil_img, encoded_text, output_path='temp.jpg'):
    # 加载或初始化EXIF数据
    exif_dict = {'0th': {}, 'Exif': {}, 'GPS': {}, 'Interop': {}, '1st': {}, 'thumbnail': None} #piexif.load(pil_img.info.get('exif', b''))  
    # 将文本编码为UTF-16小端格式（兼容EXIF的UNICODE标识）
    user_comment = encoded_text.encode('utf-16le')
    user_comment = b'UNICODE\0' + user_comment  # 前8字节为编码标识   
    # 更新EXIF中的UserComment字段
    exif_dict['Exif'][piexif.ExifIFD.UserComment] = user_comment    
    # 转换为二进制EXIF数据
    exif_bytes = piexif.dump(exif_dict)    
    # 保存图片并嵌入EXIF数据（保留原始图像质量）
    pil_img.save(output_path, exif=exif_bytes)
    
    
def read_text_from_image(image_path):
    pil_img = Image.open(image_path)
    exif_data = pil_img.info.get('exif')    
    if not exif_data:
        return None   
    exif_dict = piexif.load(exif_data)
    user_comment = exif_dict.get('Exif', {}).get(piexif.ExifIFD.UserComment, b'')   
    if not user_comment:
        return None    
    # 提取编码标识和内容
    encoding = user_comment[:8].decode('ascii', errors='ignore').strip('\x00')
    content = user_comment[8:]    
    if encoding == 'UNICODE':
        return content.decode('utf-16le')
    else:  # 回退到UTF-8解码
        return content.decode('utf-8', errors='replace')