import torch
import torch.nn as nn
from transformers import AutoModel


class DinoV2FeatureExtractor(nn.Module):
    def __init__(self, patch_size=14):
        super().__init__()
        # 1. 모델 불러오기
        self.model = AutoModel.from_pretrained('facebook/dinov2-base')
        self.patch_size = patch_size

        # 2. Backbone 가중치 고정 (Freeze)
        # RGB의 구조적 정보를 추출하는 용도이므로 DINOv2 자체는 학습시키지 않습니다.
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        x: (B, 3, H, W) 형태의 RGB 이미지 텐서
        """
        B, C, H, W = x.shape

        # 2D Feature Map의 가로/세로 그리드 크기 계산
        # 예: H=224, W=224, patch_size=14 -> h_grid=16, w_grid=16
        h_grid = H // self.patch_size
        w_grid = W // self.patch_size

        # 3. 모델 통과 (transformers 모델은 'pixel_values'로 입력을 받는 것이 표준입니다)
        outputs = self.model(pixel_values=x)

        # 4. last_hidden_state에서 CLS 토큰과 Patch 토큰 분리하기
        # 전체 형태: (B, 257, 768)
        last_hidden_state = outputs.last_hidden_state

        cls_token = last_hidden_state[:, 0, :]  # 0번째 인덱스: CLS 토큰 (B, 768)
        patch_tokens = last_hidden_state[:, 1:, :]  # 1번째 이후: Patch 토큰들 (B, 256, 768)

        # 5. 1D -> 2D Feature Map으로 재배치 (Reshape & Permute)
        # (B, h_grid*w_grid, 768) -> (B, h_grid, w_grid, 768) -> (B, 768, h_grid, w_grid)
        feature_map_2d = patch_tokens.reshape(B, h_grid, w_grid, -1).permute(0, 3, 1, 2)

        return feature_map_2d, cls_token


# ====== 테스트 해보기 ======
if __name__ == "__main__":
    model = DinoV2FeatureExtractor(patch_size=14)
    dummy_img = torch.randn(2, 3, 224, 224)  # Batch=2, 224x224 RGB 이미지

    feat_2d, cls = model(dummy_img)

    print(f"입력 이미지 크기: {dummy_img.shape}")
    print(f"변환된 2D Feature Map 크기: {feat_2d.shape}")
    # 예상 출력: torch.Size([2, 768, 16, 16])
    print(f"CLS 토큰 크기: {cls.shape}")
    # 예상 출력: torch.Size([2, 768])



