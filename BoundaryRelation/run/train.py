import json
from pathlib import Path

import torch

from data.dataset import get_loader
from loss import matching_loss
from models.matcher.relation_glue import RelationGlue
from utils.config import save_configs


class Train:
    def __init__(self, config):
        self.config = config
        self.device = config['device']
        mode = config['model_name']
        self.folder = Path(config['path']) / mode
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model = RelationGlue('D5' if mode in ('D6', 'D7') else mode,
                                  config['weighted']).to(self.device).eval()

    def forward(self, a, b):
        def move(view):
            return {k: v.to(self.device) for k, v in view.items()}
        return self.model(move(a), move(b))

    def train(self):
        if not self.model.bias.names:
            raise ValueError('D0 is frozen. Use eval.')
        save_configs(self.config, self.folder / 'train_parameters.yml')
        loader = get_loader(self.config, 'train', shuffle=True)
        opt = torch.optim.AdamW(self.model.bias.parameters(), lr=self.config['lr'],
                                weight_decay=self.config['weight_decay'])
        for epoch in range(self.config['epoch']):
            total = n = 0
            for a, b, gt in loader:
                if not gt.numel():
                    continue
                opt.zero_grad(set_to_none=True)
                scores = self.forward(a, b)['log_assignment']
                loss = matching_loss(scores, gt.to(self.device))
                loss.backward()
                opt.step()
                total += loss.item()
                n += 1
            if not n:
                raise ValueError('No GT matches in train split')
            print(epoch+1, 'loss', total/n, {k: v.item() for k, v in self.model.bias.gates.items()})
            torch.save(self.model.bias.state_dict(), self.folder / 'gates.pt')

    @torch.no_grad()
    def evaluate(self, split, checkpoint=None):
        if self.model.bias.names:
            path = checkpoint or self.folder / 'gates.pt'
            state = torch.load(path, map_location=self.device, weights_only=True)
            self.model.bias.load_state_dict(state)
        correct = positives = predictions = 0
        path = self.folder / f'{split}_matches.jsonl'
        with path.open('w', encoding='utf-8') as stream:
            for idx, (a, b, gt) in enumerate(get_loader(self.config, split)):
                out = self.forward(a, b)
                m = out['matches0'][0].cpu()
                i = torch.where(m >= 0)[0]
                j = m[i]
                u, v = gt[0].unbind(-1)
                positives += len(u)
                correct += int((m[u] == v).sum())
                predictions += len(i)
                xy = torch.cat([a['keypoints'][0, i], b['keypoints'][0, j]], dim=1)
                row = dict(index=idx, xyxy=xy.tolist(), confidence=out['confidence'][0].cpu()[i].tolist())
                stream.write(json.dumps(row) + '\n')
        print(dict(matches=predictions, gt=positives, correct=correct,
                   recall=correct/positives if positives else None))
