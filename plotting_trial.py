import matplotlib.pyplot as plt
import numpy as np
import torch


def visualize_trial(model, arm, target, segment_lengths, num_timesteps=20):
    angles = torch.zeros(3, requires_grad=False)
    hidden = torch.zeros(1, 1, 64)
    
    all_positions = []  # store arm shape at every timestep
    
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
    
    # plot the arm at the final timestep (solid line)
    final_positions = all_positions[-1]
    ax.plot(final_positions[:, 0], final_positions[:, 1], marker='o', color='blue', label='Final arm position')
    
    # plot the hand's path over time (trace of just the endpoint)
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')
    
    # plot the target
    ax.scatter(target[0], target[1], color='red', s=100, marker='x', label='Target')
    
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title(f'Target: ({target[0]:.2f}, {target[1]:.2f})')
    plt.show()

# Test on a few fixed targets after training
test_targets = [torch.tensor([1.0, 1.0]), torch.tensor([-1.5, 0.5]), torch.tensor([0.0, -2.0])]

for target in test_targets:
    visualize_trial(model, arm, target, segment_lengths)
