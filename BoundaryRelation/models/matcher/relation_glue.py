import torch
import torch.nn as nn
from lightglue.lightglue import LightGlue, normalize_keypoints, filter_matches

from models.layer.boundary import RelationBias


def cross_attention(block, x, y, bias):
    """동일한 cross logits에 bias를 한 번만 더하고 양방향으로 정규화한다."""
    def project(features):
        def heads(layer):
            return layer(features).unflatten(-1, (block.heads, -1)).transpose(1, 2)
        return heads(block.to_qk) * block.scale**0.5, heads(block.to_v)

    def update(features, logits, values):
        message = (logits.softmax(-1) @ values).transpose(1, 2).flatten(2)
        return features + block.ffn(torch.cat((features, block.to_out(message)), dim=-1))

    q0, v0 = project(x)
    q1, v1 = project(y)
    sim = q0 @ q1.transpose(-2, -1)
    if bias is not None:
        sim = sim + bias
    return update(x, sim, v1), update(y, sim.transpose(-1, -2).contiguous(), v0)


class RelationGlue(nn.Module):
    def __init__(self, mode='D5', weighted=False, matcher=None):
        super().__init__()
        self.matcher = matcher if matcher is not None else LightGlue(
            features='superpoint', flash=False, depth_confidence=-1, width_confidence=-1)
        self.matcher.requires_grad_(False).eval()
        self.bias = RelationBias(mode, weighted)

    def forward(self, left, right):
        # 가변 길이: padding 없이 이미지 쌍 단위로 처리
        def encode(view):
            pos = normalize_keypoints(view['keypoints'], view['image_size'])
            return self.matcher.input_proj(view['descriptors']), self.matcher.posenc(pos)

        x, px = encode(left)
        y, py = encode(right)
        bias = self.bias(left, right)
        for layer in self.matcher.transformers:
            x = layer.self_attn(x, px)
            y = layer.self_attn(y, py)
            x, y = cross_attention(layer.cross_attn, x, y, bias)
        scores, _ = self.matcher.log_assignment[-1](x, y)
        matches, _, confidence, _ = filter_matches(scores, self.matcher.conf.filter_threshold)
        return dict(log_assignment=scores, matches0=matches, confidence=confidence)
