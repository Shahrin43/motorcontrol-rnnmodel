# Efficient implementation equivalent to the following with bidirectional=False

import numpy as np
import torch.nn.functional as F
import torch
import torch.nn as nn
from arm_movement import Arm

class ArmRNN(nn.Module):
    def __init__(self, input_size=7, hidden_size=64, output_size=3):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size, 
                         hidden_size=hidden_size, 
                         batch_first=True)
        self.output_layer = nn.Linear(hidden_size, output_size)

        # # Weight matrices
        # self.W_ih = nn.Linear(input_size, hidden_size)    # Input to hidden
        # self.W_hh = nn.Linear(hidden_size, hidden_size)   # Hidden to hidden
        # self.W_hy = nn.Linear(hidden_size, output_size)   # Hidden to output
        
    def forward(self, x, hidden):
        rnn_out, new_hidden = self.rnn(x, hidden)
        delta_angles = self.output_layer(rnn_out)
        return delta_angles, new_hidden
    

    
