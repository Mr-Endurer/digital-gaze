# controller_net.py
import torch
from torch import nn

NUM_ACTIONS = 4  # left, right, up, down

ACTION_TO_IDX = {
    "left": 0,
    "right": 1,
    "up": 2,
    "down": 3,
}
IDX_TO_ACTION = {v: k for k, v in ACTION_TO_IDX.items()}


class ControllerNet(nn.Module):
    """
    Простейший контроллер:
    вход: 1 число (медленный сигнал)
    скрытый слой: 32
    выход: 4 логита (влево, вправо, вверх, вниз)
    """
    def __init__(self, input_dim: int = 1, hidden_dim: int = 32, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x):
        """
        x: (batch, 1)
        возвращает логиты (batch, 4)
        """
        return self.net(x)
