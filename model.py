import torch
import torch.nn as nn

class ChurNet(nn.Module):
  def __init__(self, input_size):
    super().__init__()
    self.fc1 = nn.Linear(input_size, 16)
    self.relu = nn.ReLU()
    self.fc2 = nn.Linear(16, 1)
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    x = self.fc1(x)
    x = self.relu(x)
    x = self.fc2(x)
    x = self.sigmoid(x)
    return x
