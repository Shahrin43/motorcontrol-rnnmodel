#The overall training loop structure:

#Everything must be PyTorch tensors, not numpy arrays** — since gradients need to flow through every operation. Your `forward_kinematics` function currently uses numpy, which won't allow gradients to pass through. You'll likely need a PyTorch version of it using `torch.cos`/`torch.sin` instead of `np.cos`/`np.sin`.

# The optimizer** — look up `torch.optim.Adam`. You create it once, outside the loop, passing in `model.parameters()`.

# The loss function** — a simple mean squared error between final hand position and target works well. Look up `torch.nn.functional.mse_loss` or just compute `((hand_pos - target)**2).mean()` directly.

# **4. The three-line training pattern** — every PyTorch training loop ends with these three lines in this order:
# optimizer.zero_grad(
# loss.backward()
# optimizer.step()

import torch
import torch.optim as optim
import torch.nn as nn
from arm_movement import Arm, sample_reachable_target
import matplotlib.pyplot as plt
import numpy as np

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

model = ArmRNN(input_size=7, hidden_size=64, output_size =3)
optimizer = optim.Adam(model.parameters(), lr=0.001)
segment_lengths = [0.7, 0.7, 0.9]
num_timesteps = 20
arm= Arm()
recent_loss = []  # To keep track of the last 100 losses
for episode in range(5000):
    angles = torch.zeros(3, requires_grad=False)
    #target = torch.rand(2) * 2 - 1  # random target in [-1, 1]
    target = sample_reachable_target(segment_lengths)
    hidden = torch.zeros(1, 1, 64)  # (num_layers, batch, hidden_size)
    
    for t in range(num_timesteps):
        hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
        input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
        delta_angles, hidden = model(input_vec, hidden)
        angles = angles + delta_angles.view(3)
    
    final_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
    loss = ((final_hand_pos - target) ** 2).mean()
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # Keep track of the last 100 losses
    recent_loss.append(loss.item())

    if episode % 100 == 0:
        if recent_loss:
            avg_loss = sum(recent_loss) / len(recent_loss)
            print(f"Episode {episode}, Average Loss (last {len(recent_loss)} episodes): {avg_loss:.4f}")

def visualize_trial(model, arm, target, segment_lengths, num_timesteps=20):
    angles = torch.zeros(3, requires_grad=False)
    hidden = torch.zeros(1, 1, 64)
    
    # store arm shape at every timestep
    all_positions = []  
    
    with torch.no_grad():  # no gradient tracking needed, just running the model
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            delta_angles, hidden = model(input_vec, hidden)
            angles = angles + delta_angles.view(3)
            
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            all_positions.append(positions.numpy())
    
    # Plotting
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # # plot the arm at the final timestep (solid line)
    # final_positions = all_positions[-1]
    # ax.plot(final_positions[:, 0], final_positions[:, 1], marker='o', color='green', label='Final arm position')
    
    # plot the hand's path over time (trace of just the endpoint)
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')
    

   
    # plot the arm at each timestep (faded lines)
    final_positions = all_positions[-1]

    #plot the first two arm segments
    ax.plot(final_positions[:3, 0], final_positions[:3, 1], marker='o', color='blue', linewidth=2, label='Arm segments')
    
    #plotting the last arm segment to find the arm segment
    ax.plot(final_positions[2:, 0], final_positions[2:, 1], marker='o', color='orange', linewidth=2, label='Last arm segment(paw)')

    # plot the target
    ax.scatter(target[0], target[1], color='red', s=100, marker='x', label='Target')
    
    # ax.set_xlim(-3, 3)
    # ax.set_ylim(-3, 3)
    limit = sum(segment_lengths) + 0.5
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title(f'Target: ({target[0]:.2f}, {target[1]:.2f})')
    plt.show()

# Test 
#test_targets = [torch.tensor([1.0, 1.0]), torch.tensor([-1.5, 0.5]), torch.tensor([0.0, -2.0])]
test_targets = [sample_reachable_target(segment_lengths) for _ in range(5)]

for target in test_targets:
    visualize_trial(model, arm, target, segment_lengths) 





