import torch
import torch.nn as nn

import tqdm

from model import LCAGenerator, Discriminator


class Trainer:
    def __init__(self):
        self.model = LCAGenerator()
        self.discriminator = Discriminator()
    
    def fit(self):
        pass
