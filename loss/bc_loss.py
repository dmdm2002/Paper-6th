import torch
import torch.nn as nn
import torch.nn.functional as F


class BandwiseCausalLoss(nn.Module):
    def __init__(self, in_channels=768):
        super().__init__()
        # 주파수를 가르는 기준점 (예시: Low, High로만 단순화)
        self.r_low = 0.3
        self.r_high = 0.7

    def _get_frequency_bands(self, x):
        """ FFT를 통해 주파수 밴드를 분리합니다. """
        B, C, H, W = x.shape
        fft = torch.fft.fft2(x, dim=(-2, -1), norm='ortho')
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))

        # 중심(저주파)으로부터의 거리 계산
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        rr = torch.sqrt((yy - H // 2) ** 2 + (xx - W // 2) ** 2).to(x.device)
        rr = rr / rr.max()

        # Hard Mask 대신 Soft Mask (Sigmoid 등)를 쓰면 더 좋습니다. 여기선 직관성을 위해 Hard 마스크 사용
        mask_low = (rr < self.r_low).float().unsqueeze(0).unsqueeze(0)
        mask_mid = ((rr >= self.r_low) & (rr < self.r_high)).float().unsqueeze(0).unsqueeze(0)
        mask_high = (rr >= self.r_high).float().unsqueeze(0).unsqueeze(0)

        # IFFT로 다시 Spatial 도메인으로 복원 (Low, Mid, High 밴드 피처맵)
        x_low = torch.fft.ifft2(torch.fft.ifftshift(fft_shift * mask_low, dim=(-2, -1)), norm='ortho').real
        x_mid = torch.fft.ifft2(torch.fft.ifftshift(fft_shift * mask_mid, dim=(-2, -1)), norm='ortho').real
        x_high = torch.fft.ifft2(torch.fft.ifftshift(fft_shift * mask_high, dim=(-2, -1)), norm='ortho').real

        return x_low, x_mid, x_high

    def _compute_causality_matrix(self, feat):
        """
        Linear Attention의 원리를 이용해 특징 맵의 인과관계(Causality Graph)를 추출합니다.
        feat: (B, C, H, W)
        Return: (B, C, C) 크기의 상관관계 행렬
        """
        B, C, H, W = feat.shape
        N = H * W
        feat_flat = feat.view(B, C, N)

        # 비음수 보장 (phi 함수 역할)
        feat_act = F.elu(feat_flat) + 1.0

        # 채널 간의 상관관계 행렬 (C x C) 계산 -> 이것이 도메인 간에 유지되어야 할 인과관계
        # 정규화를 위해 N으로 나눔
        causality_matrix = torch.bmm(feat_act, feat_act.transpose(1, 2)) / N

        # L2 정규화 (Matrix 단위)
        causality_matrix = F.normalize(causality_matrix, p=2, dim=-1)
        return causality_matrix

    def forward(self, feat_rgb, feat_ir):
        """
        feat_rgb: DINOv2(Real RGB)
        feat_ir: DINOv2(Generated IR)
        """
        # 1. 주파수 분해
        rgb_low, rgb_mid, rgb_high = self._get_frequency_bands(feat_rgb)
        ir_low, ir_mid, ir_high = self._get_frequency_bands(feat_ir)

        # 2. 인과관계(Causality) 행렬 추출
        C_rgb_low = self._compute_causality_matrix(rgb_low)
        C_ir_low = self._compute_causality_matrix(ir_low)

        C_rgb_mid = self._compute_causality_matrix(rgb_mid)
        C_ir_mid = self._compute_causality_matrix(ir_mid)

        # 3. Loss 계산 (Low와 Mid는 형태와 의미가 유지되어야 하므로 일치시킴)
        loss_low = F.mse_loss(C_ir_low, C_rgb_low)
        loss_mid = F.mse_loss(C_ir_mid, C_rgb_mid)

        # High-Frequency 제어
        # 고주파(텍스처)는 IR에서 억제되어야 합니다.
        # 따라서 RGB의 고주파 인과관계를 따라가게 하는 것이 아니라, IR의 고주파 인과관계 자체가 0(또는 최소화)이 되도록 유도할 수 있습니다.
        C_ir_high = self._compute_causality_matrix(ir_high)
        # 생성된 IR에 불필요한 고주파 질감이 생기지 않도록 영행렬(Zero)에 가깝게 누름
        loss_high = torch.mean(C_ir_high ** 2)

        # 최종 Loss 조합 (가중치 조절 가능)
        total_loss = (1.0 * loss_low) + (0.5 * loss_mid) + (0.1 * loss_high)

        return total_loss

