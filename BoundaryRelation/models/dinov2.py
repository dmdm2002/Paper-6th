import torch
import torch.nn.functional as F
from lightglue import SuperPoint
from PIL import Image
import numpy as np

from models.layer.boundary import BoundarySampler


class Extractor:
    def __init__(self, config):
        self.device = config['device']
        self.sp = SuperPoint(max_num_keypoints=config['max_keypoints']).eval().to(self.device)
        local = config.get('dino_repo')
        repo = local or 'facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8'
        self.dino = torch.hub.load(repo, config['backbone_model'],
                                   source='local' if local else 'github',
                                   trust_repo=True, skip_validation=True).eval().to(self.device)
        self.sampler = BoundarySampler(**config['boundary'])
        self.long_edge = config['image_size']

    @torch.no_grad()
    def __call__(self, path):
        with Image.open(path) as image:
            x = torch.from_numpy(np.array(image.convert('RGB'))).to(self.device)
        h, w = x.shape[:2]
        x = x.permute(2, 0, 1).float()[None] / 255.
        pred = self.sp.extract(x, resize=None)
        p = pred['keypoints'][0]
        if not len(p):
            raise ValueError(f'No SuperPoint detections: {path}')
        # DINO 입력만 14의 배수로 변경하고 xy 좌표계는 원본 유지
        gh, gw = [max(2, round(n * self.long_edge / max(h, w) / 14)) for n in (h, w)]
        resized = F.interpolate(x, (14*gh, 14*gw), mode='bicubic', align_corners=False,
                                antialias=True).clamp(0, 1)
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        tokens = self.dino.forward_features((resized-mean)/std)['x_norm_patchtokens']
        z = tokens[0].T.reshape(-1, gh, gw)
        size = x.new_tensor([w, h])
        view = self.sampler(z, p, size)
        view.update(keypoints=p, image_size=size, descriptors=pred['descriptors'][0])
        return {k: v.cpu() for k, v in view.items()}, z
