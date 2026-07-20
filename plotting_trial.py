import torch
import torch.optim as optim
import torch.nn as nn
from torch.optim import optimizer 
from arm_movement import Arm, sample_reachable_target
import matplotlib.pyplot as plt
import numpy as np

#this comment is to check why I can't commit to github!!
class ArmRNN(nn.Module):
    def __init__(self, input_size=7, hidden_size=64, output_size=3):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size,
                          hidden_size=hidden_size, num_layers=1, batch_first=True,
                          nonlinearity='tanh')  # batch_first=True means input shape is (batch, seq, feature)
        self.output_layer = nn.Linear(hidden_size, output_size)

        # Weight matrices
        # self.W_ih = nn.Linear(input_size, hidden_size)    # Input to hidden
        # self.W_hh = nn.Linear(hidden_size, hidden_size)   # Hidden to hidden
        # self.W_hy = nn.Linear(hidden_size, output_size)   # Hidden to output

    def forward(self, x, hidden):
        rnn_out, new_hidden = self.rnn(x, hidden)
        delta_angles = self.output_layer(rnn_out)
        return delta_angles, new_hidden

def training(model, arm, segment_lengths,grad_history, weight_history, num_timesteps=20):
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  # 0.0005 with 500 iterations runs good
    recent_loss = []  # To keep track of the last 100 losses
    all_loss = []
    for episode in range(10000):
        angles = torch.zeros(3, requires_grad=False)
        hidden = torch.zeros(1, 1, 64)  # (num_layers, batch, hidden_size)
        episode_loss = 0  # Initialize episode loss
        target = sample_reachable_target(segment_lengths)
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            delta_angles, hidden = model(input_vec, hidden)
            angles = angles + delta_angles.view(3)
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            # all_positions.append(positions.detach().numpy())

            finalhand_pos = positions[-1]
            # weight increase for later steps
            weight = (t + 1) / num_timesteps  # weight increases linearly from 1/num_timesteps to 1
            episode_loss += weight * ((finalhand_pos - target) ** 2).mean()
            # dist_to_target = torch.norm(finalhand_pos[-1] - target).item()

        # average loss over timesteps
        loss = episode_loss / num_timesteps
        optimizer.zero_grad()
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        #for plotting the gradient over time and weight changes over time
        grad_history['rnn_ih_grad'].append(model.rnn.weight_ih_l0.grad.norm().item())
        grad_history['rnn_hh_grad'].append(model.rnn.weight_hh_l0.grad.norm().item())
        grad_history['output_grad'].append(model.output_layer.weight.grad.norm().item())
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        #weight after optimizer runs
        weight_history['rnn_ih_weight'].append(model.rnn.weight_ih_l0.norm().item())
        weight_history['rnn_hh_weight'].append(model.rnn.weight_hh_l0.norm().item())
        weight_history['output_weight'].append(model.output_layer.weight.norm().item())
        

        # Keep track of the last 100 losses
        all_loss.append(loss.item())
        recent_loss.append(loss.item())
        if episode % 100 == 0:
            # if recent_loss:
            avg_loss = sum(recent_loss) / len(recent_loss)
            print(f"Episode {episode}, Average Loss (last {len(recent_loss)} episodes): {avg_loss:.4f}")
            print(total_norm)
            recent_loss = []  # reset for the next 100 episodes
    return all_loss

# def plotting_grad():

#     pass

def visualize_trial(model, arm, target, segment_lengths, all_positions, num_timesteps=20):

    print("Target:", target)
    # print("Final hand position:", finalhand_pos if 'finalhand_pos' in dir() else all_positions[-1])
    # print("Distance:", torch.norm(all_positions[-1] - target).item())
    angles = torch.zeros(3, requires_grad=False)
    hidden = torch.zeros(1, 1, 64)
    all_positions = []

    with torch.no_grad():
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            delta_angles, hidden = model(input_vec, hidden)
            angles = angles + delta_angles.view(3)
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            all_positions.append(positions.numpy())

    # Plotting
    fig, ax = plt.subplots(figsize=(6, 6))

    # plot the hand's path over time (trace of just the endpoint)
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')

    # plot the arm at each timestep (faded lines)
    final_positions = all_positions[-1]

    # plot the first two arm segments
    ax.plot(final_positions[:3, 0], final_positions[:3, 1], marker='o', color='blue', linewidth=2, label='Arm segments')

    # plotting the last arm segment to find the arm segment
    ax.plot(final_positions[2:, 0], final_positions[2:, 1], marker='o', color='orange', linewidth=2,
            label='Last arm segment(paw)')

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



def main():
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
    model = ArmRNN(input_size=7, hidden_size=64, output_size=3)
    segment_lengths = [1.0, 0.6, 0.8]
    arm = Arm()
    all_loss = training(model, arm, segment_lengths, grad_history, weight_history, num_timesteps = 20)
    print("before viz:", model.output_layer.weight[0,0].item())
    test_targets = [sample_reachable_target(segment_lengths) for _ in range(7)]
    for target in test_targets:
        print("Training for next target")
        
        visualize_trial(model, arm, target, segment_lengths,20)
        print("after viz:", model.output_layer.weight[0,0].item())


if __name__ == '__main__':
    main()