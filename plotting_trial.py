import random
import torch
import torch.optim as optim
import torch.nn as nn
from torch.optim import optimizer 
from arm_movement import Arm, sample_reachable_target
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

        # Weight matrices
        # self.W_ih = nn.Linear(input_size, hidden_size)    # Input to hidden
        # self.W_hh = nn.Linear(hidden_size, hidden_size)   # Hidden to hidden
        # self.W_hy = nn.Linear(hidden_size, output_size)   # Hidden to output

    def forward(self, x, hidden):
        rnn_out, new_hidden = self.rnn(x, hidden)
        delta_angles = self.output_layer(rnn_out)
        return delta_angles, new_hidden

def training(model, arm, segment_lengths,num_timesteps=20):
    optimizer = optim.Adam(model.parameters(), lr=0.0001)   
    recent_loss = []  # To keep track of the last 100 losses
    all_loss = []
    for episode in range(20000):
        angles = torch.zeros(3, requires_grad=False)
        hidden = torch.zeros(1, 1,128)  # (num_layers, batch, hidden_size)
        episode_loss = 0  # Initialize episode loss
        target = sample_reachable_target(segment_lengths)
        start_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)
        short_dist = torch.norm(target- start_hand_pos).item()
        path_length = 0.0
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            delta_angles, hidden = model(input_vec, hidden)
            angles = angles + delta_angles.view(3)
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            finalhand_pos = positions[-1]
            dist_to_target = torch.norm(finalhand_pos - target).item()
            step_dist = torch.norm(finalhand_pos - hand_pos).item()
            path_length +=dist_to_target

            # weight increase for later steps
            weight = (t + 1) / num_timesteps  # weight increases linearly from 1/num_timesteps to 1
            episode_loss += weight * (((target- finalhand_pos) ** 2).mean()).sqrt()

            if dist_to_target < 0.05:
                break 
        efficiency_penalty = path_length- short_dist
        efficiency_coef = 0.01
        # average loss over timesteps
        loss = (episode_loss / (t+1)) + efficiency_coef *efficiency_penalty
        optimizer.zero_grad()
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # Keep track of the last 100 losses
        all_loss.append(loss.item())
        recent_loss.append(loss.item())
        if episode % 100 == 0:
            # if recent_loss:
            avg_loss = sum(recent_loss) / len(recent_loss)
            print(f"Episode {episode}, Average Loss (last {len(recent_loss)} episodes): {avg_loss:.4f}")
            print(total_norm)
            recent_loss = []  # reset for the next 100 episodes

        #for hidden to hidden layer
        # for r, c in tracked_hh_indices:
        #     tracked_hh_weights[f"({r}, {c})"].append(
        #         model.rnn.weight_hh_l0[r,c].item()
        #     )

        # for r, c in track_output_indices:
        #     tracked_output_weights[f"OUT({r}, {c})"].append(
        #         model.output_layer.weight[r, c].item()
        #     )
    return all_loss

#a function to see how one episode is executed and record everything that happens during an episode
# def rollout_episode(model, arm, segment_lengths, target, num_timesteps=15):

    angles = torch.zeros(3)
    hidden = torch.zeros(1, 1, 128)

    trajectory = {
        "angles": [],
        "delta_angles": [],
        "hand_positions": [],
        "hidden_states": [],
        "distances": []
    }

    for t in range(num_timesteps):
        hand_pos = arm.forward_kinematics_torch(angles,segment_lengths)[-1]
        input_vec = torch.cat([angles,hand_pos,target]).view(1,1,7)
        delta_angles, hidden = model(input_vec, hidden)
        angles = angles + delta_angles.view(3)
        hand_pos = arm.forward_kinematics_torch(angles,segment_lengths)[-1]
        distance = torch.norm(hand_pos - target)

        trajectory["angles"].append(
            angles.detach().clone()
        )

        trajectory["delta_angles"].append(
            delta_angles.detach().clone()
        )

        trajectory["hand_positions"].append(
            hand_pos.detach().clone()
        )

        trajectory["hidden_states"].append(
            hidden.detach().clone()
        )

        trajectory["distances"].append(
            distance.detach().clone()
        )

    return trajectory 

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

def plotting_weight(tracked_hh_weights, tracked_output_weights):
    fig, axes = plt.subplots(2,1,figsize=(12, 10))
    episodes_range = np.arange(len(weight_history['output_weight_mean'])) 
    # Plot the 10 hidden-to-hidden weights
    for name, values in tracked_hh_weights.items():
        axes[0].plot(values, linewidth=1,color = 'tab:blue', alpha=0.5, label=name)

    # Plot the 3 output-layer weights
    for name, values in tracked_output_weights.items():
        axes[0].plot(values,
                color ='tab:red',
                linewidth=3,
                linestyle='--',
                label=name)
    axes[0].set_title("Evolution of Selected Weights During Training")
    axes[0].set_xlabel("Training Episode")
    axes[0].set_ylabel("Weight Value")
    axes[0].grid(True, linestyle=':', alpha=0.6)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].plot(episodes_range, weight_history['output_weight_mean'], label='Output Linear Layer Weights', color='tab:green') 
    axes[1].set_title("Weight Matrix Magnitudes ($L_2$ Norm) Over Training", fontsize=12, fontweight='bold') 
    axes[1].set_ylabel("Weight Norm") 
    axes[1].grid(True, linestyle=':', alpha=0.6) 
    axes[1].legend() 
    

    plt.tight_layout()
    plt.show()
    


def visualize_trial(model, arm, target, segment_lengths, num_timesteps=20):
    # print("Final hand position:", finalhand_pos if 'finalhand_pos' in dir() else all_positions[-1])
    # print("Distance:", torch.norm(all_positions[-1] - target).item())
    angles = torch.zeros(3, requires_grad=False)
    hidden = torch.zeros(1, 1, 128)
    delta_history = []
    angle_history = []
    distance_history = []
    hidden_history =[]
    all_positions = []
    with torch.no_grad():
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            delta_angles, hidden = model(input_vec, hidden)
            angles = angles + delta_angles.view(3)
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            final_hand_pos = positions[-1]

            all_positions.append(
                positions.detach().cpu().numpy()
    )
            delta_history.append(
                delta_angles.squeeze().detach().cpu().numpy()
    )
            angle_history.append(
                angles.detach().numpy())

            hidden_history.append(
                hidden.squeeze().detach().cpu().numpy()
    )
            distance_history.append(
                torch.norm(final_hand_pos - target).item())
                

            
    final_positions = all_positions[-1]
    # Plotting
    fig, ax = plt.subplots(figsize=(6, 6))

    # plot the hand's path over time (trace of just the endpoint)
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')

    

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
    return {
    "trajectory": hand_path,
    "angles": angle_history,
    "delta_angles": delta_history,
    "distance": distance_history,
    "hidden": hidden_history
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
    all_loss = training(model, arm, segment_lengths, num_timesteps=20)
    plotting_loss(all_loss)

    #plotting_weight(tracked_hh_weights,tracked_output_weights,weight_history)
    target = sample_reachable_target(segment_lengths)
    targy= (sample_reachable_target(segment_lengths) for _ in range(7))
    print("\nEvaluating trained controller")
    print("Target:", target)

    for tar in targy:
        results = visualize_trial(model,arm,tar, segment_lengths,num_timesteps=20)
        
    print(np.array(results["delta_angles"]).shape)
    print(np.array(results["angles"]).shape)
    print(np.array(results["hidden"]).shape)

    # ==========================================================
    # 6. Diagnostic plots
    # ==========================================================
    plot_distance(results)

    plot_joint_angles(results)

    plot_delta_angles(results)

    plot_hidden_norm(results)


if __name__ == '__main__':
    main()


#correctly calculate the distance
#loss function
#initialization of the loss function
#computing the if the distance is getting smaller
#backpropagation 