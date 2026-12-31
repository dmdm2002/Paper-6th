# DINOv2 Boundary Relation + LightGlue

Paper-6th 독립 실험. 기존 프로젝트 파일을 수정하지 않는다.
모든 명령은 이 폴더에서 실행한다. Python 3.11, PyTorch 2.5.1 / torchvision 0.20.1 권장.

## 설치 / 테스트

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

테스트는 소형 무작위 LightGlue로 양방향 attention 동등성, gate 역전파, 마스크, 경계 방향, E0를 검사한다.
실제 실행에는 최초 SuperPoint, LightGlue, DINOv2 가중치 다운로드가 필요하다.
DINOv2 소스는 configs.yml의 dino_repo에 로컬 checkout 경로를 지정할 수 있다.
CPU 실행은 각 명령에 --device cpu를 추가한다. 데이터와 가중치는 저장소에 포함하지 않는다.

## 입력 및 실행

train.jsonl과 val.jsonl에 장면을 분리해 한 줄에 한 쌍을 기록한다.
경로는 JSONL 위치 기준이며 좌표는 원본 이미지의 0-based (x,y) 픽셀이다.
H는 image0에서 image1로 가는 3x3 homography이다. 비평면 ScanNet은 depth와 pose로
가시성을 확인한 대응점 xyxy를 외부에서 준비한다. 두 형식을 섞지 않는다.

```json
{"image0":"a.jpg","image1":"b.jpg","xyxy":[[100,140,120,172],[32,53,31,55]],"wrong0":"c.jpg","wrong1":"d.jpg"}
{"image0":"a.jpg","image1":"a.jpg","H":[[1,0,0],[0,1,0],[0,0,1]]}
```

위 예시는 형식 설명용이다. D7은 모든 행에 두 donor가 필요하다. 같은 split에서 원본과 다른 장면을 각각 선택한다.
라벨 없는 추론에서는 H와 xyxy를 생략할 수 있다. 학습은 검출점에 연결되는 양성 GT가 필요하다.

```bash
python main.py --path outputs --task prepare --manifest train.jsonl --split train
python main.py --path outputs --task prepare --manifest val.jsonl --split val
python main.py --path outputs --task e0 --split val
python main.py --path outputs --task eval --model D0
python main.py --path outputs --task train --model D5
python main.py --path outputs --task eval --model D5
python main.py --path outputs --task eval --model D6 --checkpoint outputs/D5/gates.pt
```

prepare는 outputs/cache/<split>에 쌍별 .pt를 생성한다. 캐시가 있으면 중단한다.
전처리 조건 또는 데이터가 바뀌면 새 --path를 사용한다. train은 항상 train 캐시를 읽는다.
모델별 폴더에는 train_parameters.yml, gates.pt, 평가 결과 <split>_matches.jsonl이 저장된다.
반복 실행 시 같은 이름의 결과는 덮어쓴다. 결과 index는 빈 줄을 제외한 입력 순서이다.
정답은 gt_radius 안에서 한 검출점을 한 번만 사용한다. 양성 NLL만 최적화하며 미표기 점은 무시한다.
eval은 매칭 수, GT 인덱스 일치 수와 recall을 출력한다. 상대 자세 AUC 평가기는 포함하지 않는다.

## 구현과 대조군

DINOv2 ViT-S/14 패치의 가로·세로 이웃 간 1-cos가 min_jump 이상인 중점을 경계 후보로 둔다.
최근접 후보의 법선은 두 패치 중심을 잇는 축으로 근사하고 키포인트 쪽을 Self로 정한다.
원본 좌표에서 양쪽 offset px에 있는 특징을 bilinear sampling 후 각각 L2 정규화한다.
radius 밖, 양쪽 좌표 이탈, 방향 미정, 차분 norm 미달은 유효하지 않다.
r = normalize(self - other). 두 영상 사이의 Self, Other, r 코사인 행렬을
각각 독립적인 0 초기화 scalar gate로 가중합해 모든 LightGlue cross-attention의 softmax 직전에 더한다.
역방향은 전치행렬을 쓴다. weighted=true이면 양쪽 차분 norm/2의 곱으로 추가 가중한다.
백본과 matcher는 고정하고 gate만 학습한다. Flash, early stopping, pruning은 비활성화한다.
메모리는 두 영상의 키포인트 수의 곱에 비례한다. 메모리가 부족하면 max_keypoints를 낮춘다.

| 모델 | bias |
| --- | --- |
| D0 | 없음. 평가 전용 |
| D1 | 모든 키포인트의 DINOv2 point similarity |
| D2 | Self |
| D3 | Self + Other |
| D4 | Relation만 |
| D5 | Self + Other + Relation |
| D6 | D5와 같은 구조에서 양쪽 영상의 유효 Other를 독립적으로 셔플 |
| D7 | D5와 같은 구조에서 별개 영상의 DINO 맵을 원본 좌표계에 맞춰 사용 |

이 표는 실행 코드 기준으로 D0–D7을 고정한다. D5-D3으로 차분의 추가 효과를 본다.
D6/D7 재학습과 D5 체크포인트를 사용한 추론 교란을 분리한다.
D7은 valid 분포도 바뀐다. DINO 패치 불연속은 실제 객체 경계의 근사이며 클래스 GT가 아니다.
E0는 양쪽 유효 GT마다 정답 검출점 반경 5px 밖의 유효 후보 중 SuperPoint 유사도 최대인 한 점을 사용한다.
coverage, 양성/음성 평균, gap, ranking(동점 0.5)을 출력한다. 모든 비교는 공통 부분집합에서 수행한다.

## 참고

- [DINOv2](https://github.com/facebookresearch/dinov2)
- [LightGlue](https://github.com/cvg/LightGlue) — CrossBlock의 projection/FFN 및 assignment 재사용
- [Sem-MASt3R](https://openaccess.thecvf.com/content/ICCV2025W/CALIPOSE/html/Tenore_Sem-MASt3R_Semantically_Guided_Feature_Matching_with_MASt3R_ICCVW_2025_paper.html)

## 사전 학습 모델 통합 확인

`python smoke.py`는 CPU로 합성 평행 이동 쌍을 생성하고 사전 학습된 세 모델로 prepare, E0, D5 한 스텝, 저장 및 재로딩, 평가를 확인한다. 동일 쌍을 재사용하므로 일반화 성능 실험으로 해석하지 않는다. 임시 데이터는 종료 시 삭제한다.
