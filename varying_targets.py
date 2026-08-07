import random
from turtle import distance
import torch
import torch.optim as optim
import torch.nn as nn
from torch.optim import optimizer 
from arm_movement import Arm, sample_reachable_target, make_target_sequence
import matplotlib.pyplot as plt
import numpy as np

#this comment is to check why I can't commit to github!!
class ArmRNN(nn.Module):
    def __init__(self, input_size=7, hidden_size=128, output_size=3):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size,
                          hidden_size=hidden_size, num_layers=1, batch_first=True,
                          nonlinearity='tanh')  # batch_first=True means input shape is (batch, seq, feature)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        rnn_out, new_hidden = self.rnn(x, hidden)
        # delta_angles = self.output_layer(rnn_out)
        delta_angles = 0.1 * torch.tanh(self.output_layer(rnn_out))
        return delta_angles, new_hidden

def training(model, arm, segment_lengths,num_timesteps=40):
    optimizer = optim.Adam(model.parameters(), lr=0.0001)   
    recent_loss = []  # To keep track of the last 100 losses
    all_loss = []
    
    for episode in range(20000):
        angles = torch.zeros(3, requires_grad=False)
        hidden = torch.zeros(1, 1,128)  # (num_layers, batch, hidden_size)
        episode_loss = 0  # Initialize episode loss
        distance_history = []
        hold_steps= 40
        # target = sample_reachable_target(segment_lengths)
        sample_target_fn = lambda: sample_reachable_target(segment_lengths)
        target_sequence = make_target_sequence(num_timesteps, hold_steps, sample_target_fn=sample_target_fn)
        start_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
        # path_length = 0.0
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            # input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            current_target = target_sequence[t]
            current_target = torch.as_tensor(current_target, dtype=torch.float32)
            rnn_input = torch.cat([angles, hand_pos, current_target]).view(1,1,7)
            # debug print statement
            delta_angles, hidden = model(rnn_input, hidden)
            angles = angles + delta_angles.view(3)
            # angles = angles + 0.1 * torch.tanh(delta_angles.view(3))
            new_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
       
            # weight increase for later steps
            # weight = (t + 1) / num_timesteps  # weight increases linearly from 1/num_timesteps to 1
            tracking_error= ((current_target- new_hand_pos) ** 2).mean()
            episode_loss += tracking_error
            distance = torch.norm(current_target - new_hand_pos)
            distance_history.append(distance.item())
        waypoint_hits = []

        for segment_start in range(0, num_timesteps, hold_steps):
            current_hold = min(hold_steps,num_timesteps-segment_start)
            segment_end = segment_start + current_hold
            min_dist_in_segment = min(distance_history[segment_start:segment_end])
            waypoint_hits.append(min_dist_in_segment <= 0.05)
                        
        loss = (episode_loss / num_timesteps) 
        optimizer.zero_grad()
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # Keep track of the last 100 losses
        all_loss.append(loss.item())
        recent_loss.append(loss.item())
        if episode % 100 == 0:
            avg_loss = sum(recent_loss) / len(recent_loss)
            print(f"Episode {episode}, Average Loss (last {len(recent_loss)} episodes): {avg_loss:.4f}")
            print(total_norm)
            recent_loss = []  # reset for the next 100 episodes
    return all_loss


def plotting_grad(grad_history, weight_history):
        fig, axes = plt.subplots(2, 1, figsize=(12, 10)) 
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

def plotting_loss(all_loss):
    block_size = 1000

    mean_loss = []
    episode_numbers = []

    for i in range(0, len(all_loss), block_size):
        block = all_loss[i:i + block_size]
        mean_loss.append(np.mean(block))
        episode_numbers.append(i + len(block))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(episode_numbers, mean_loss, marker='o', linewidth=2,
            label=f'Average Loss per {block_size} Episodes')

    ax.set_title("Average Training Loss Over Time", fontsize=12, fontweight='bold')
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Average Loss")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.show()  

# def visualize_trial(model, arm, segment_lengths, num_timesteps=40, hold_steps=10):
#     angles = torch.zeros(3, requires_grad=False)
#     hidden = torch.zeros(1, 1, 128)
#     sample_target_fn = lambda: sample_reachable_target(segment_lengths)
#     target_sequence = make_target_sequence(num_timesteps, hold_steps, sample_target_fn=sample_target_fn)
#     delta_history = []
#     angle_history = []
#     distance_history = []
#     hidden_history =[]
#     all_positions = []
#     target_history = []
#     distance_history = []
#     trajectory = []
#     hold_steps = 10
#     with torch.no_grad():
#         for t in range(num_timesteps):
#             hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
#             current_target = target_sequence[t]
#             current_target = torch.as_tensor(current_target, dtype=torch.float32)
#             rnn_input = torch.cat([angles, hand_pos, current_target]).view(1,1,7)
#             delta_angles, hidden = model(rnn_input, hidden)
#             angles = angles + delta_angles.view(3)
#             new_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
#             positions = arm.forward_kinematics_torch(angles, segment_lengths)
#             trajectory.append(new_hand_pos.detach().numpy())
#             target_history.append(current_target.detach().numpy())
#             distance_history.append(torch.norm(current_target - new_hand_pos).item())

#             angle_history.append(angles.detach().numpy())
#             delta_history.append(delta_angles.detach().numpy())
#             hidden_history.append(hidden.detach().numpy())

#             all_positions.append(positions.detach().cpu().numpy()
#     )
#             delta_history.append(delta_angles.squeeze().detach().cpu().numpy()
#     )
#             angle_history.append(angles.detach().numpy())

#             hidden_history.append(hidden.squeeze().detach().cpu().numpy()
#     )
#             distance_history.append(torch.norm(new_hand_pos - current_target).item())

#             target_history = np.array(target_history)

            
#             if torch.norm(new_hand_pos - current_target).item() <= 0.01:
#                 break
        
#     final_positions = all_positions[-1]
#     print("Final hand position:", new_hand_pos if 'new_hand_pos' in dir() else positions[-1])
#     print("Distance:", torch.norm(positions[-1] - current_target).item())

#     #  Plotting
#     fig, ax = plt.subplots(figsize=(6, 6))

#     # plot the hand's path over time (trace of just the endpoint)
#     hand_path = np.array([pos[-1] for pos in all_positions])
#     ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')

    

#     # plot the first two arm segments
#     ax.plot(final_positions[:3, 0], final_positions[:3, 1], marker='o', color='blue', linewidth=2, label='Arm segments')

#     # plotting the last arm segment to find the arm segment
#     ax.plot(final_positions[2:, 0], final_positions[2:, 1], marker='o', color='orange', linewidth=2,
#             label='Last arm segment(paw)')

#     # plot the target
#     # ax.scatter(current_target[0], current_target[1], color='red', s=100, marker='x', label='Target')

#     ax.scatter(target_history[:,0],target_history[:,1], c='red', marker='x')
#     # ax.set_xlim(-3, 3)
#     # ax.set_ylim(-3, 3)
#     limit = sum(segment_lengths) + 0.5
#     ax.set_xlim(-limit, limit)
#     ax.set_ylim(-limit, limit)
#     ax.set_aspect('equal')
#     ax.legend()
#     ax.set_title(f'Target: ({current_target[0]:.2f}, {current_target[1]:.2f})')
#     plt.show()
#     return {
#     "trajectory": trajectory,
#     "targets": target_history,
#     "distance": distance_history,
#     "angles": angle_history,
#     "delta_angles": delta_history,
#     "hidden": hidden_history,
# }

def visualize_trial(model, arm, segment_lengths, num_timesteps=40, hold_steps=40):
    model.eval()

    angles = torch.zeros(3)
    hidden = torch.zeros(1, 1, 128)

    # Generate a new target sequence
    sample_target_fn = lambda: sample_reachable_target(segment_lengths)
    target_sequence = make_target_sequence(
        num_timesteps,
        hold_steps,
        sample_target_fn
    )

    trajectory = []
    target_history = []
    distance_history = []
    angle_history = []
    delta_history = []
    hidden_history = []
    all_positions = []

    with torch.no_grad():

        for t in range(num_timesteps):

            # Current hand position
            hand_pos = arm.forward_kinematics_torch(
                angles,
                segment_lengths
            )[-1]

            # Current target
            current_target = torch.as_tensor(
                target_sequence[t],
                dtype=torch.float32
            )

            # Build network input
            rnn_input = torch.cat(
                [angles, hand_pos, current_target]
            ).view(1, 1, 7)

            # Predict controller output
            delta_angles, hidden = model(rnn_input, hidden)

            # Update arm
            angles = angles + delta_angles.view(3)

            # Forward kinematics after movement
            positions = arm.forward_kinematics_torch(
                angles,
                segment_lengths
            )

            new_hand_pos = positions[-1]

            # Save histories
            trajectory.append(new_hand_pos.cpu().numpy())
            target_history.append(current_target.cpu().numpy())
            distance_history.append(
                torch.norm(new_hand_pos - current_target).item()
            )

            angle_history.append(angles.cpu().numpy())
            delta_history.append(
                delta_angles.squeeze().cpu().numpy()
            )
            hidden_history.append(
                hidden.squeeze().cpu().numpy()
            )
            all_positions.append(
                positions.cpu().numpy()
            )

            

    # Convert to arrays
    trajectory = np.array(trajectory)
    target_history = np.array(target_history)
    angle_history = np.array(angle_history)
    delta_history = np.array(delta_history)
    hidden_history = np.array(hidden_history)
    distance_history = np.array(distance_history)

    final_positions = all_positions[-1]

    # -------- Plot --------

    fig, ax = plt.subplots(figsize=(6, 6))

    # Hand trajectory
    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        '--',
        color='gray',
        linewidth=2,
        label='Hand trajectory'
    )

    # Final arm
    ax.plot(
        final_positions[:3, 0],
        final_positions[:3, 1],
        'o-',
        color='blue',
        linewidth=2,
        label='Arm'
    )

    # Paw segment
    ax.plot(
        final_positions[2:, 0],
        final_positions[2:, 1],
        'o-',
        color='orange',
        linewidth=3,
        label='Paw'
    )

    # Plot ONLY unique targets
    unique_targets = target_history[::hold_steps]

    ax.scatter(
        unique_targets[:, 0],
        unique_targets[:, 1],
        color='red',
        marker='x',
        s=120,
        label='Targets'
    )

    # Optional: connect target sequence
    ax.plot(
        unique_targets[:, 0],
        unique_targets[:, 1],
        ':',
        color='red',
        alpha=0.5
    )

    limit = sum(segment_lengths) + 0.5
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')

    ax.set_title("Varying Target Tracking")
    ax.legend()

    plt.show()

    print("Final hand position:", trajectory[-1])
    print("Final target:", unique_targets[-1])
    print("Final distance:", distance_history[-1])
    print("Generated targets:")

    for i in range(0, num_timesteps, hold_steps):
        print(f"Step {i}: {target_sequence[i]}")

    return {
        "trajectory": trajectory,
        "targets": target_history,
        "distance": distance_history,
        "angles": angle_history,
        "delta_angles": delta_history,
        "hidden": hidden_history,
    }
"""
    this function will plot distance to target against each timestep.
    We want to see whether the controller is approaching the target 
    or doing something

"""

def plot_distance(results):

    distance = results["distance"]

    plt.figure(figsize=(7,4))

    plt.plot(
        range(len(distance)),
        distance,
        marker='o',
        linewidth=2
    )

    plt.xlabel("Timestep")
    plt.ylabel("Distance to Target")
    plt.title("Distance to Target During Movement")
    plt.grid(True)

    plt.show()

"""
    Plot the three joint angles over time.
"""

def plot_joint_angles(results):
    """
    Plot the three joint angles over time.
    """

    angles = np.array(results["angles"])

    plt.figure(figsize=(8,5))

    labels = ["1st arm", "2nd arm", "3rd arm"]

    for i in range(3):
        plt.plot(
            angles[:, i],
            linewidth=2,
            label=labels[i]
        )

    plt.xlabel("Timestep")
    plt.ylabel("Joint Angle (rad)")
    plt.title("Joint Angles During Movement")
    plt.grid(True)
    plt.legend()

    plt.show()

"""
    Plot the control signals produced by the RNN.
"""

def plot_delta_angles(results):

    delta = np.array(results["delta_angles"])

    plt.figure(figsize=(8,5))

    labels = ["Δ 1starm", "Δ2ndarm", "Δ3rdarm"]

    for i in range(3):
        plt.plot(
            delta[:, i],
            linewidth=2,
            label=labels[i]
        )

    plt.xlabel("Timestep")
    plt.ylabel("Change in Angle")
    plt.title("Control Signals Produced by the RNN")
    plt.grid(True)
    plt.legend()

    plt.show()


"""
    Plot the magnitude of the hidden state over time.
   
"""
def plot_hidden_norm(results):

    hidden = np.array(results["hidden"])

    hidden_norm = np.linalg.norm(hidden, axis=1)

    plt.figure(figsize=(7,4))

    plt.plot(
        hidden_norm,
        marker='o',
        linewidth=2
    )

    plt.xlabel("Timestep")
    plt.ylabel("Hidden State Norm")
    plt.title("Hidden State Activity")
    plt.grid(True)

    plt.show()


def main():
    model = ArmRNN(input_size=7, hidden_size=128, output_size=3)
    arm = Arm()
    segment_lengths = [1.0, 0.6, 0.8]

    #the variables belowe are called for training function
    all_loss = training(model, arm, segment_lengths, num_timesteps=40)
    plotting_loss(all_loss)
    
    print("\nEvaluating trained controller")

    
    results = visualize_trial(model, arm, segment_lengths, num_timesteps=40,hold_steps=40)
            
    # print(np.array(results["trajectory"]).shape)
    # print(np.array(results["targets"]).shape)
    # print(np.array(results["distance"]).shape)
    # print(np.array(results["angles"]).shape)
    # print(np.array(results["delta_angles"]).shape)
    # print(np.array(results["hidden"]).shape)

   
    # Diagnostic plots
    
    # plot_distance(results)

    # # plot_joint_angles(results)

    # plot_delta_angles(results)

    # plot_hidden_norm(results)


if __name__ == '__main__':
    main()


