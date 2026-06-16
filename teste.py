from models.latinx.inference import LatinX
from models.g2p.predictor import Charylu_G2P
from models.armodel.inference import ConditinedFlattenARCodecDecoder

print("imports ok")

import torch
from models.latinx.inference import LatinX

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
model = LatinX(device=device)
print("model loaded")
