# D5 loss ablation (L0–L4)

같은 D5 구조, 초기 gate 0, 동결된 SuperPoint/DINOv2/LightGlue를 사용해 **세 gate만** 학습한다.
기존 D5 checkpoint를 이어서 학습하지 않는다. 각 조건마다 optimizer와 shuffle generator를 초기화하고
동일한 순서와 positive 집합을 사용한다. 기존 학습기와 셔플 순서가 다를 수 있어 같은 실행의 L0가 비교 기준이다.

| 조건 | Positive NLL | Unmatched NLL | Sampson | Bias 분산 |
|---|---|---|---|---|
| L0 | O | | | |
| L1 | O | O | | |
| L2 | O | | O | |
| L3 | O | O | O | |
| L4 | O | O | O | O |

## 실행

BoundaryRelation 디렉터리에서 기존 configs.yml과 D5 캐시를 사용한다. HDF5를 읽으려면 h5py가 필요하다.

```bash
python -m pip install h5py
python loss_experiment.py --path outputs --train-manifest manifests/train.jsonl --val-manifest manifests/val.jsonl
```

기본값은 5개 조건을 차례로 학습하고 마지막 epoch의 가중치로 val을 평가한다.
기존 결과를 보호하기 위해 학습 출력 폴더가 이미 있으면 중단한다. --out으로 새 폴더를 지정한다.

```bash
# 빠른 확인
python loss_experiment.py --path outputs --groups L0 L3 L4 --epochs 1 --bootstrap 100 --out outputs/pilot
# 원격 기본 prepare가 depth 행에서 빈 GT를 생성한 경우 train과 val 정답 재구성
python loss_experiment.py --path outputs --rebuild-gt --out outputs/depth_run
# 저장한 결과를 독립 test split에서 평가
python loss_experiment.py --path outputs --task eval --out outputs/depth_run --split test --val-manifest manifests/test.jsonl
```

--task train은 학습만 수행한다. --task eval은 settings.yml에 기록된 rebuild_gt와 모델 설정을 사용한다.
일부 조건만 학습한 경우 평가에서도 같은 --groups를 지정한다. 평가를 다시 하면 해당 split CSV는 갱신된다.
기존 로컬 평가기로 재현하는 경우 모델명은 D5, checkpoint만 각 L*/gates.pt로 바꾼다.

## 입력 규약

- outputs/cache/{train,val,test}/0000000.pt ... 순서와 manifest가 정확히 같아야 한다. 현재 캐시에는
  원본 pair_id가 없어 길이와 파일 번호만 검사할 수 있다. 원본 prepare에 쓴 JSONL을 사용한다.
- 각 캐시는 (view0, view1, gt) 형태이며 gt는 int64 [K,2]의 검출점 인덱스다.
  view는 원본 좌표 keypoints, image_size=[W,H], descriptors, point, self_feat, other, valid를 포함한다.
- JSONL에는 원본 K0, K1, R, t (X1 = R X0 + t), 고유 pair_id를 사용한다. 순수 회전과 0 baseline은 지원하지 않는다.
  깊이 재투영에는 실제 스케일의 t가 필요하다. depth0, depth1은 manifest 기준 상대 경로 또는 절대 경로이며
  원본과 정렬된 2D z-depth HDF5의 depth 키 또는 .npy를 사용한다. 단위가 다르면 depth_scale을 설정한다.
- L1/L3/L4 학습은 깊이 또는 명시적인 unmatched0, unmatched1 인덱스 목록을 요구한다.
  L0/L2만 사용하고 캐시 GT가 있으면 깊이가 필요 없다. --rebuild-gt는 양쪽 depth를 반드시 사용한다.
- 기본 모드는 기존 positive를 보존한다. --rebuild-gt는 양방향 depth 일관성과 상호 최근접 검사를 통과한
  gt_radius 이내의 투영 쌍을 사용한다. 캐시 자체는 변경하지 않는다.
- 유효한 투영이 화면을 negative_radius 이상 벗어나거나, 깊이가 일치하는 위치에 negative_radius 이내
  후보가 전혀 없을 때만 미매칭으로 표시한다. 깊이 누락, 화면 안의 깊이 불일치, 모호한 후보는 무시한다.
  단, 기존 양성은 항상 우선한다. 모든 조건에서 positive 없는 쌍은 학습에서 제외하고 pose 평가에는 유지한다.

## 목적함수 및 결과

- 최종 assignment의 positive NLL에 loss_configs.yml의 계수를 곱한 항을 더한다.
  미매칭은 마지막 열과 행의 -log(1-matchability)를 방향별 평균 후 1/2씩 합한다. 빈 방향은 0이다.
- 기하 항은 행과 열의 미매칭 부분을 제외한 soft assignment의 확률로
  e / (e + tau²)를 가중 평균한다. e는 픽셀 좌표의 제곱 Sampson 거리이고 tau는 기본 3px이다.
  퇴화한 후보는 제외한다. 이 항은 에피폴라 선을 따라 발생한 오정합을 검출할 수 없다.
- Bias 항은 실제로 주입된 bias의 행/열별 모집단 분산 평균이다. 초기값 0.5, 0.01, 0.001은 탐색용이다.
- supervision.csv에서 학습 대상 수와 음성 수를 먼저 확인한다. L*/history.csv는 원시 loss, 가중합 total,
  gate를 기록한다. L*/gradient_audit.csv는 epoch 첫 3개 유효 쌍에 대해 각 가중 loss의 gate별 편미분을 기록한다.
  --audit-steps 0으로 끌 수 있다. 편미분의 부호는 AdamW의 실제 업데이트 부호와 다를 수 있다.
- val/summary.csv의 nll_pair는 기존 positive NLL로 모든 조건에서 동일하게 계산한다. precision은
  캐시 GT 기준이다. 부분 GT에서는 실제 기하 precision을 과소평가할 수 있다.
  pose는 gate_ablation.py의 OpenCV RANSAC (--ransac-px 1.0)을 사용한다.
  val/pairs.csv는 쌍별 결과, val/paired_ci.csv는 각 조건과 L0, L3과 L1/L2, L4와 L3의
  AUC 차이(앞 조건 − 뒤 조건, 0~1 단위)에 대한 10,000회 paired bootstrap 95% 구간이다.
  --bootstrap 0으로 끈다. 구간은 개별 비교용이며 다중 비교와 scene 의존성을 보정하지 않는다.
