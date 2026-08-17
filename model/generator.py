import torch
import torch.nn as nn

from dinov2 import DinoV2FeatureExtractor
from lca import LCABlock
from decoder import Decoder


class LCAGenerator(nn.Module):
    def __init__(self, patch_size=14, lca_num_blocks=2):
        super().__init__()

        self.dino_v2 = DinoV2FeatureExtractor(patch_size=patch_size)
        self.lca_block = LCABlock(dim=768, num_blocks=lca_num_blocks)
        self.decoder = Decoder(input_dim=768, ngf=256, n_blocks=0, output_channels=1, target_size=224)

    def forward(self, x):
        dino_feature = self.dino_v2(x)
        lca_feature, all_attention_maps = self.lca_block(dino_feature)
        dec_feature = self.decoder(lca_feature)

        return dec_feature


