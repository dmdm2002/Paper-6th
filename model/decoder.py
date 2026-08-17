import torch
import torch.nn as nn
import torch.nn.functional as F


class LCAResnetBlock(nn.Module):
    """ CycleGAN의 핵심인 ResNet 블록 """

    def __init__(self, dim):
        super().__init__()
        self.conv_block = nn.Sequential(
            # 가장자리에 검은 테두리가 생기는 아티팩트를 방지하는 Reflection 패딩
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.ReLU(True),

            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(dim)
        )

    def forward(self, x):
        # 입력 구조(콘텐츠)를 그대로 보존하며 스타일만 더하는 Residual 연결
        return x + self.conv_block(x)


class Decoder(nn.Module):
    def __init__(self, input_dim=768, ngf=256, n_blocks=6, output_channels=1, target_size=224):
        """
        input_dim: DINOv2 출력 채널 수 (base 기준 768)
        ngf: 네트워크 내부 기본 채널 수
        n_blocks: ResNet 블록 개수 (보통 6개 또는 9개 사용)
        output_channels: IR 이미지 채널 수 (흑백이면 1)
        """
        super().__init__()
        self.target_size = target_size

        # 1. 차원 축소 (DINOv2의 무거운 768 채널 -> 256 채널)
        model = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(input_dim, ngf, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True)
        ]

        # 2. ResNet 블록 (LCA가 넘겨준 '온도 매핑 룰'을 주변 픽셀로 부드럽게 확산)
        # for _ in range(n_blocks):
        #     model += [ResnetBlock(ngf)]

        # 3. Upsampling (크기 확장)
        # DINOv2의 출력이 보통 16x16이므로, 4번 확장하여 256x256으로 만듭니다.
        # 16 -> 32 -> 64 -> 128 -> 256
        upsample_config = [
            (ngf, ngf // 2),  # 256 -> 128 채널 (Size: 32x32)
            (ngf // 2, ngf // 4),  # 128 -> 64 채널  (Size: 64x64)
            (ngf // 4, ngf // 8),  # 64 -> 32 채널   (Size: 128x128)
            (ngf // 8, ngf // 16)  # 32 -> 16 채널   (Size: 256x256)
        ]

        for in_features, out_features in upsample_config:
            model += [
                nn.ConvTranspose2d(in_features, out_features,
                                   kernel_size=3, stride=2,
                                   padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(True)
            ]

        # 4. 최종 출력 레이어
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf // 16, output_channels, kernel_size=7, padding=0),
            nn.Tanh()  # 이미지를 -1 ~ 1 범위로 출력 (학습 시 Target IR도 -1~1로 정규화 필수)
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        # x: DINOv2 + LCA 모듈을 거친 Feature Map (예: B, 768, 16, 16)
        out = self.model(x)

        # [중요] CycleGAN 기본 방식대로 확장하면 256x256이 됩니다.
        # DINOv2의 입력인 224x224와 정확히 맞추고 싶다면, 마지막에 Interpolation 적용
        if out.shape[-1] != self.target_size:
            out = F.interpolate(out, size=(self.target_size, self.target_size), mode='bilinear', align_corners=False)

        return out


# ====== 테스트 ======
if __name__ == "__main__":
    # DINOv2 + LCA의 출력이라고 가정한 더미 텐서
    dummy_feature = torch.randn(1, 768, 16, 16)

    decoder = Decoder(input_dim=768, target_size=224)
    ir_image = decoder(dummy_feature)

    print(f"입력 특징 크기: {dummy_feature.shape}")
    print(f"생성된 IR 이미지 크기: {ir_image.shape}")  # torch.Size([2, 1, 224, 224]