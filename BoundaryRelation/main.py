import argparse
import json
from pathlib import Path

import torch

from data.dataset import get_loader, prepare
from utils.config import get_configs, save_configs
from utils.metric import e0


def main():
    parser = argparse.ArgumentParser(description='DINOv2 Boundary Relation')
    parser.add_argument('--path', required=True, help='실험 결과 경로')
    parser.add_argument('--config', default='configs.yml')
    parser.add_argument('--task', required=True, choices=['prepare', 'train', 'eval', 'e0'])
    parser.add_argument('--model', choices=[f'D{i}' for i in range(8)], default='D5')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--manifest', help='입력 이미지 쌍 JSONL')
    parser.add_argument('--checkpoint', help='평가용 gate 가중치')
    parser.add_argument('--device', help='cpu / cuda')
    args = parser.parse_args()
    config = get_configs(args.config)
    config.update(path=args.path, model_name=args.model, device=args.device or config['device'])
    torch.manual_seed(config['seed'])
    root = Path(args.path) / 'cache' / args.split

    if args.task == 'prepare':
        if not args.manifest:
            parser.error('prepare requires --manifest')
        prepare(config, args.manifest, root)
        save_configs(config, root / 'config.yml')
    elif args.task == 'e0':
        print(json.dumps(e0(get_loader(config, args.split), config['negative_radius']), indent=2))
    else:
        from run.train import Train
        trainer = Train(config)
        if args.task == 'train':
            trainer.train()
        else:
            trainer.evaluate(args.split, args.checkpoint)


if __name__ == '__main__':
    main()
