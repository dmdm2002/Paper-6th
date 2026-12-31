"""Run from BoundaryRelation with python smoke.py. Downloads the three pretrained models."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data.dataset import prepare, get_loader
from run.train import Train
from utils.config import get_configs
from utils.metric import e0


def main(root):
    torch.set_num_threads(2)
    torch.manual_seed(1004)
    rng = np.random.default_rng(1004)
    img = Image.new('RGB', (320, 240), 'white')
    draw = ImageDraw.Draw(img)
    for _ in range(240):
        x, y = rng.integers([0, 0], [290, 205]).tolist()
        color = tuple(rng.integers(0, 220, 3).tolist())
        draw.rectangle((x, y, x+20, y+24), fill=color, outline='black')
    img.save(root / 'left.png')
    img.crop((8, 0, 328, 240)).save(root / 'right.png')
    row = dict(image0='left.png', image1='right.png', H=[[1, 0, -8], [0, 1, 0], [0, 0, 1]])
    manifest = root / 'pair.jsonl'
    manifest.write_text(json.dumps(row), encoding='utf-8')
    config = get_configs('configs.yml')
    config.update(device='cpu', path=str(root), image_size=280, max_keypoints=128,
                  epoch=1, model_name='D5')
    config['boundary'].update(min_jump=0.01, min_norm=0.001)
    prepare(config, manifest, root / 'cache' / 'train')
    report = e0(get_loader(config, 'train'), 5)
    print('E0 evaluated', report['evaluated'], 'GT', report['gt'])
    trainer = Train(config)
    trainer.train()
    gates = torch.stack(list(trainer.model.bias.parameters()))
    assert torch.isfinite(gates).all() and gates.abs().sum() > 0
    trainer.evaluate('train')
    output = json.loads((root / 'D5' / 'train_matches.jsonl').read_text(encoding='utf-8'))
    assert len(output['xyxy']) == len(output['confidence']) > 0
    print('Pretrained smoke test passed')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
