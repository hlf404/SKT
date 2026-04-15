import torch
import torch.nn as nn
from collections import OrderedDict
from timm.models.layers import trunc_normal_

from models.TabularModel import TabularModel
from models.ImagingModel import ImagingModel
from models.Transformer import TabularTransformerEncoder
from utils.tools import GSPlugin

class MultimodalModel(nn.Module):
  """
  Evaluation model for imaging and tabular data.
  """
  def __init__(self, args) -> None:
    super(MultimodalModel, self).__init__()

    self.imaging_model = ImagingModel(args)
    self.tabular_model = TabularModel(args)

    in_dim = 2048
    self.head = nn.Linear(in_dim, args.num_classes)

  def forward(self, x: torch.Tensor):
    x_im = self.imaging_model.encoder(x[0])[0].squeeze()
    x_tab = self.tabular_model.encoder(x[1]).squeeze()
    return x_im, x_tab

  def forward_image(self, x):
    x_im = self.imaging_model.encoder(x)[0].squeeze()
    return x_im

  def forward_table(self, x):
    x_tab = self.tabular_model.encoder(x).squeeze()
    return x_tab