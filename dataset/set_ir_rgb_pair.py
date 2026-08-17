import os
import glob
import json
import shutil
from pathlib import Path
from tqdm import tqdm  # 진행률 표시를 위해 사용 (pip install tqdm 필요)


def organize_multi_dataset(rgb_json_paths, ir_json_path, source_base_dir, target_base_dir, dataset_name):
    """
    여러 RGB JSON 파일과 하나의 IR JSON 파일을 읽어 RGB와 IR 이미지를 매칭하여 복사합니다.
    image_root 필드를 기준으로 파일명으로 매칭합니다.
    """
    # 1. 타겟 폴더 경로 설정 및 생성
    target_rgb_dir = Path(target_base_dir) / dataset_name / "RGB"
    target_ir_dir = Path(target_base_dir) / dataset_name / "IR"

    target_rgb_dir.mkdir(parents=True, exist_ok=True)
    target_ir_dir.mkdir(parents=True, exist_ok=True)

    # 2. IR JSON 파일 로드 (IR 데이터는 하나의 파일)
    with open(ir_json_path, 'r', encoding='utf-8') as f:
        ir_data = json.load(f)

    # IR 데이터를 파일명을 키로 하는 딕셔너리로 변환
    ir_dict = {}
    for item in ir_data:
        image_root = item.get("image_root")
        if image_root:
            filename = Path(image_root).name
            ir_dict[filename] = item

    print(f"IR 데이터: {len(ir_dict)}개 로드됨")

    # 3. RGB JSON 파일들 로드 및 IR과 매칭
    rgb_files = []
    for rgb_json_path in rgb_json_paths:
        with open(rgb_json_path, 'r', encoding='utf-8') as f:
            rgb_data = json.load(f)
            rgb_files.extend(rgb_data)

    print(f"RGB 데이터: {len(rgb_files)}개 로드됨")

    matched_count = 0
    skipped_count = 0

    # 4. 데이터 순회 및 복사
    for i, rgb_item in enumerate(tqdm(rgb_files)):
        rgb_image_root = rgb_item.get("image_root")
        if not rgb_image_root:
            skipped_count += 1
            continue

        rgb_filename = Path(rgb_image_root).name

        # IR 데이터에서 동일한 파일명 찾기
        ir_item = ir_dict.get(rgb_filename)
        if not ir_item:
            skipped_count += 1
            continue

        # RGB와 IR 경로 결정 (image_root 사용)
        rgb_rel_path = rgb_image_root
        ir_rel_path = ir_item.get("image_root")

        if not rgb_rel_path or not ir_rel_path:
            skipped_count += 1
            continue

        # 원본 이미지의 절대 경로 조합
        src_rgb_path = Path(source_base_dir) / rgb_rel_path
        src_ir_path = Path(source_base_dir) / ir_rel_path

        if not src_rgb_path.exists() or not src_ir_path.exists():
            print(f"경고: 원본 파일을 찾을 수 없습니다 -> {src_rgb_path} 또는 {src_ir_path}")
            skipped_count += 1
            continue

        # 타겟 폴더로 복사
        dst_rgb_path = target_rgb_dir / src_rgb_path.name
        dst_ir_path = target_ir_dir / src_ir_path.name

        shutil.copy2(src_rgb_path, dst_rgb_path)
        shutil.copy2(src_ir_path, dst_ir_path)
        matched_count += 1

    print(f"✅ [{dataset_name}] 데이터셋 정리가 완료되었습니다!")
    print(f"매칭된 페어: {matched_count}개")
    print(f"건너뜀: {skipped_count}개")
    print(f"RGB 저장 위치: {target_rgb_dir}")
    print(f"IR 저장 위치: {target_ir_dir}")


if __name__ == "__main__":
    # ==========================================
    # 사용자 환경에 맞게 경로를 설정해주세요.
    # ==========================================

    # JSON 파일 경로
    root = "./dataset/json_file/"

    # RGB JSON 파일들 (domain1, domain2)
    RGB_JSON_FILES = [
        f"{root}sub-dataset1-RGB-domain1.json",
        f"{root}sub-dataset2-RGB-domain2.json"
    ]

    # IR JSON 파일 (domain5)
    IR_JSON_FILE = f"{root}sub-dataset5-IR-domain5.json"

    # 원본 이미지가 있는 최상위 폴더 경로
    SOURCE_DIR = "D:/LIG/1st_paper/dataset/OpenEarthSensing/ALL_data"

    # 새롭게 정리될 데이터셋이 저장될 폴더 경로
    TARGET_DIR = "D:/LIG/1st_paper/dataset/OpenEarthSensing/organized_dataset"

    # 현재 정리하는 데이터셋의 이름 (폴더명으로 사용됨)
    DATASET_NAME = "rgb_ir_matched"

    organize_multi_dataset(RGB_JSON_FILES, IR_JSON_FILE, SOURCE_DIR, TARGET_DIR, DATASET_NAME)