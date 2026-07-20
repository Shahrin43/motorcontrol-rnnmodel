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
    def __init__(self, input_size=7, hidden_size=64, output_size= 3):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size, 
                         hidden_size=hidden_size,num_layers=1, batch_first=True, nonlinearity='tanh')  # batch_first=True means input shape is (batch, seq, feature)
        self.output_layer = nn.Linear(hidden_size, output_size)
        
    def forward(self, x, hidden):
        rnn_out, new_hidden = self.rnn(x, hidden)
        delta_angles = self.output_layer(rnn_out)
        return delta_angles, new_hidden
    

model = ArmRNN(input_size=7, hidden_size=64, output_size=3)
optimizer = optim.Adam(model.parameters(), lr=0.001)
recent_loss = []  # To keep track of the last 100 losses
all_loss = []
segment_lengths = [1.0, 0.6,0.8]
num_timesteps = 20
arm= Arm()


def visualize_trial(model, arm, target, segment_lengths, num_timesteps=20):
    all_positions = []
    recent_loss = []

    weight_history = {
    'rnn_ih_weight': [],  # Input-to-hidden layer weights
    'rnn_hh_weight': [],  # Hidden-to-hidden layer weights
    'output_weight': []   # Fully connected output weights
}
    grad_history = {
        'rnn_ih_grad': [],
        'rnn_hh_grad': [],
        'output_grad': []
    }

    for episode in range(10000):
        angles = torch.zeros(3, requires_grad=False)
        hidden = torch.zeros(1, 1, 64)  # (num_layers, batch, hidden_size)
        episode_loss = 0

        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            delta_angles, hidden = model(input_vec, hidden)
            angles = angles + delta_angles.view(3)
            finalhand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            all_positions.append(positions.detach().numpy())

            weight = (t + 1) / num_timesteps
            episode_loss += weight * ((finalhand_pos - target) ** 2).mean()

        loss = episode_loss / num_timesteps
        optimizer.zero_grad()
        loss.backward()
        grad_history['rnn_ih_grad'].append(model.rnn.weight_ih_l0.grad.norm().item())
        grad_history['rnn_hh_grad'].append(model.rnn.weight_hh_l0.grad.norm().item())
        grad_history['output_grad'].append(model.output_layer.weight.grad.norm().item())
        optimizer.step()

        weight_history['rnn_ih_weight'].append(model.rnn.weight_ih_l0.norm().item())
        weight_history['rnn_hh_weight'].append(model.rnn.weight_hh_l0.norm().item())
        weight_history['output_weight'].append(model.output_layer.weight.norm().item())

        all_loss.append(loss.item())
        recent_loss.append(loss.item())
        if episode % 100 == 0 and recent_loss:
            avg_loss = sum(recent_loss) / len(recent_loss)
            print(f"Episode {episode}, Average Loss (last {len(recent_loss)} episodes): {avg_loss:.4f}")
            recent_loss = []

    # Plotting
    fig, ax = plt.subplots(figsize=(6, 6))
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')

    final_positions = all_positions[-1]
    ax.plot(final_positions[:3, 0], final_positions[:3, 1], marker='o', color='blue', linewidth=2, label='Arm segments')
    ax.plot(final_positions[2:, 0], final_positions[2:, 1], marker='o', color='orange', linewidth=2, label='Last arm segment(paw)')
    ax.scatter(target[0], target[1], color='red', s=100, marker='x', label='Target')

    limit = sum(segment_lengths) + 0.5
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title(f'Target: ({target[0]:.2f}, {target[1]:.2f})')
    plt.show()

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    # 
    episodes_range = np.arange(len(weight_history['rnn_ih_weight']))

    axes[0].plot(episodes_range, weight_history['rnn_ih_weight'], label='RNN Input-to-Hidden ($W_{ih}$)', color='tab:blue')
    axes[0].plot(episodes_range, weight_history['rnn_hh_weight'], label='RNN Hidden-to-Hidden ($W_{hh}$)', color='tab:orange')
    axes[0].plot(episodes_range, weight_history['output_weight'], label='Output Linear Layer Weights', color='tab:green')
    axes[0].set_title("Weight Matrix Magnitudes ($L_2$ Norm) Over Training", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Weight Norm")
    axes[0].grid(True, linestyle=':', alpha=0.6)
    axes[0].legend()

    axes[1].plot(episodes_range, grad_history['rnn_ih_grad'], label='RNN Input-to-Hidden Grad', color='tab:blue', alpha=0.3)
    axes[1].plot(episodes_range, grad_history['rnn_hh_grad'], label='RNN Hidden-to-Hidden Grad', color='tab:orange', alpha=0.3)
    axes[1].plot(episodes_range, grad_history['output_grad'], label='Output Layer Grad', color='tab:green', alpha=0.6)
    axes[1].set_title("Raw Gradient Magnitudes Before Clipping", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Training Episodes")
    axes[1].set_ylabel("Gradient Norm")
    axes[1].set_yscale('log')
    axes[1].grid(True, linestyle=':', alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.show()

# Test
#test_targets = [torch.tensor([1.0, 1.0]), torch.tensor([-1.5, 0.5]), torch.tensor([0.0, -2.0])]
test_targets = [sample_reachable_target(segment_lengths) for _ in range(7)]

for target in test_targets:
    visualize_trial(model, arm, target, segment_lengths)




