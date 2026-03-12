import os
import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw


INPUT_FILE = "CID-SMILES"          # 你的输入文件
OUTPUT_ROOT = "smiles_images"      # 输出总目录
GROUP_SIZE = 10000                 # 每组 10000 个
IMG_SIZE = (800, 800)              # 图片尺寸
JPEG_QUALITY = 95                  # jpg质量


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

from rdkit import Chem
from rdkit.Chem import Draw
from PIL import Image
import numpy as np


def mol_to_tight_image(mol, scale=1.1, base_size=800):
    """
    生成最小外接矩形分子图
    scale: 外接矩形放大倍数
    base_size: 初始绘图大小
    """

    # 先画一个较大的透明背景图
    img = Draw.MolToImage(mol, size=(base_size, base_size))

    # 转 numpy
    arr = np.array(img)

    # 找到非白色区域
    mask = np.any(arr < 250, axis=2)

    coords = np.argwhere(mask)

    if coords.size == 0:
        return img

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    h = y1 - y0
    w = x1 - x0

    # 放大 1.1 倍
    cy = (y0 + y1) // 2
    cx = (x0 + x1) // 2

    h = int(h * scale)
    w = int(w * scale)

    y0 = max(cy - h // 2, 0)
    y1 = min(cy + h // 2, arr.shape[0])
    x0 = max(cx - w // 2, 0)
    x1 = min(cx + w // 2, arr.shape[1])

    cropped = img.crop((x0, y0, x1, y1))

    return cropped

def get_group_info(index, output_root, group_size):
    """
    index: 从 0 开始的有效分子编号
    """
    group_id = index // group_size + 1
    group_name = f"group_{group_id:05d}"
    group_dir = os.path.join(output_root, group_name)
    images_dir = os.path.join(group_dir, "images")
    csv_path = os.path.join(group_dir, f"{group_name}.csv")
    return group_id, group_name, group_dir, images_dir, csv_path


def open_group_csv(csv_path):
    """
    如果 csv 不存在，写入表头
    """
    file_exists = os.path.exists(csv_path)
    f = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["cid", "smiles", "image_path"])
    return f, writer


def main():
    ensure_dir(OUTPUT_ROOT)

    failed_csv = os.path.join(OUTPUT_ROOT, "failed_records.csv")
    failed_exists = os.path.exists(failed_csv)
    failed_f = open(failed_csv, "a", newline="", encoding="utf-8")
    failed_writer = csv.writer(failed_f)
    if not failed_exists:
        failed_writer.writerow(["line_number", "cid", "smiles", "reason"])

    current_group_name = None
    current_csv_file = None
    current_csv_writer = None

    valid_count = 0
    total_count = 0
    failed_count = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            total_count += 1

            # 按空白分割：第一列 CID，第二列 SMILES
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                failed_writer.writerow([line_number, "", line, "format_error"])
                failed_count += 1
                continue

            cid, smiles = parts[0], parts[1].strip()

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                failed_writer.writerow([line_number, cid, smiles, "invalid_smiles"])
                failed_count += 1
                continue

            # 为了画图更规范，可计算2D坐标
            try:
                Chem.rdDepictor.Compute2DCoords(mol)
            except Exception:
                pass

            # 计算当前分组
            _, group_name, group_dir, images_dir, csv_path = get_group_info(
                valid_count, OUTPUT_ROOT, GROUP_SIZE
            )

            # 切换分组时，关闭旧 csv，打开新 csv
            if current_group_name != group_name:
                if current_csv_file is not None:
                    current_csv_file.close()

                ensure_dir(group_dir)
                ensure_dir(images_dir)
                current_csv_file, current_csv_writer = open_group_csv(csv_path)
                current_group_name = group_name

            # 图片文件名：用 CID，避免太长
            img_filename = f"{cid}.jpg"
            img_path = os.path.join(images_dir, img_filename)

            try:
                # img = Draw.MolToImage(mol, size=IMG_SIZE)
                img = mol_to_tight_image(mol, scale=1.1)
                img.save(img_path, format="JPEG", quality=JPEG_QUALITY)
            except Exception as e:
                failed_writer.writerow([line_number, cid, smiles, f"image_save_error: {e}"])
                failed_count += 1
                continue

            # CSV里保存相对路径，更方便迁移
            relative_img_path = os.path.relpath(img_path, OUTPUT_ROOT)
            current_csv_writer.writerow([cid, smiles, relative_img_path])

            valid_count += 1

            if valid_count % 1000 == 0:
                print(
                    f"Processed valid={valid_count}, total={total_count}, failed={failed_count}"
                )

    if current_csv_file is not None:
        current_csv_file.close()
    failed_f.close()

    print("\nDone.")
    print(f"Total lines:   {total_count}")
    print(f"Valid images:  {valid_count}")
    print(f"Failed lines:  {failed_count}")
    print(f"Output folder: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()