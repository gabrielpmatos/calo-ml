# spCNN/SS3L_3D.py
# 3D SpConv Single Stream 3-Layer CNN with fixed pooling for small z-dimension

import spconv.pytorch as spconv
from torch import nn
from spconv.pytorch import SparseMaxPool3d


class CalorimeterCNN(nn.Module):
    
