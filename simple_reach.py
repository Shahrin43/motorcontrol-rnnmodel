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
        target = sample_reachable_target(segment_lengths)
        start_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
        short_dist = torch.norm(target- start_hand_pos).item()
        path_length = 0.0
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)

            # debug print statement
            if episode == 19999:          # only print the last training episode
                print(f"\nStep {t}")
                print("Angles BEFORE :", angles.detach().numpy())

            delta_angles, hidden = model(input_vec, hidden)

            #debug print statement
            if episode == 19999:
                print("Delta angles  :", delta_angles.view(3).detach().numpy())

            angles = angles + delta_angles.view(3)

            #another debug statement
            if episode == 19999:
                print("Angles AFTER  :", angles.detach().numpy())

            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            finalhand_pos = positions[-1]
            dist_to_target = torch.norm(finalhand_pos - target).item()
            step_dist = torch.norm(finalhand_pos - hand_pos).item()
            path_length +=step_dist

            #another debug statement(pheww)
            if episode == 19900:
                print("Hand position :", finalhand_pos.detach().numpy())
                print("Distance      :", dist_to_target)
                print("Step move     :", step_dist)
                    
            # weight increase for later steps
            weight = (t + 1) / num_timesteps  # weight increases linearly from 1/num_timesteps to 1
            episode_loss += weight * (((target- finalhand_pos) ** 2).mean())

            if dist_to_target <= 0.01:
                break 
        
        efficiency_penalty = path_length- short_dist
        efficiency_coef = 0.05
        # average loss over timesteps
        loss = (episode_loss / (t+1)) + efficiency_coef *efficiency_penalty
        optimizer.zero_grad()
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # Keep track of the last 100 losses
        all_loss.append(loss.item())
        np.save('basic_model_loss.npy', np.array(all_loss))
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

    fig, ax = plt.subplots(figsize=(3.5, 3.5))

    ax.plot(episode_numbers, mean_loss, marker='o', linewidth=2,
            label=f'Average Loss per {block_size} Episodes')

    ax.set_title("Average Training Loss Over Time", fontsize=12, fontweight='bold')
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Average Loss")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.show()  

def visualize_trial(model, arm, target, segment_lengths, num_timesteps=40):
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
            
            if torch.norm(final_hand_pos - target).item() <= 0.01:
                break
    final_positions = all_positions[-1]
    print("Final hand position:", final_hand_pos if 'final_hand_pos' in dir() else positions[-1])
    print("Distance:", torch.norm(positions[-1] - target).item())

    #  Plotting
    fig, ax = plt.subplots(figsize=(4, 3.5))

    # plot the hand's path over time (trace of just the endpoint)
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.6, label='Hand trajectory')


    # plot the first two arm segments
    ax.plot(final_positions[:3, 0], final_positions[:3, 1], marker='o', color='blue', linewidth=3.5, label='Arm segments')

    # plotting the last arm segment to find the arm segment
    ax.plot(final_positions[2:, 0], final_positions[2:, 1], marker='o', color='orange', linewidth=4,
            label='Last arm segment(paw)')

    # plot the target
    ax.scatter(target[0], target[1], color='red', s=100, marker='x', label='Target')

    # ax.set_xlim(-3, 3)
    # ax.set_ylim(-3, 3)
    limit = sum(segment_lengths) + 0.5
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.legend(
    fontsize=6,
    handlelength=2.0,
    handleheight=0.6,
    handletextpad=0.3,
    borderpad=0.2,
    labelspacing=0.15,
    markerscale=0.5,
    loc="lower right"
)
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

    fig, ax = plt.subplots(figsize=(3.5,2.5))

    ax.plot(
        range(len(distance)),
        distance,
        marker='o',
        markersize=2.5,
        linewidth=1.5
    )
# plt.show()
    ax.set_xlabel("Timestep", fontsize=9)
    ax.set_ylabel("Distance to Target", fontsize=9)
    # ax.set_title("Distance to Target During Movement", fontsize=13)
    # Make the numbers on the axes smaller too
    ax.tick_params(axis='both', labelsize=8)
    ax.grid(True)
    ax.legend(fontsize=7)
    # Automatically prevents labels from being cut off
    fig.tight_layout()
    plt.show()
"""
    Plot the three joint angles over time.
"""

def plot_joint_angles(results):
    """
    Plot the three joint angles over time.
    """

    angles = np.array(results["angles"])

    fig, ax = plt.subplots(figsize=(3.5,2.5))

    labels = ["1st arm", "2nd arm", "3rd arm"]

    for i in range(3):
        ax.plot(
            angles[:, i],
            linewidth=1.5,
            label=labels[i]
        )

    # plt.xlabel("Timestep")
    # plt.ylabel("Joint Angle (rad)")
    # plt.title("Joint Angles During Movement")
    # plt.grid(True)
    # plt.legend()

    # plt.show()
    ax.set_xlabel("Timestep", fontsize=9)
    ax.set_ylabel("Joint Angle (rad)", fontsize=9)
    ax.set_title("Joint Angles During Movement", fontsize=10)

    # Make the numbers on the axes smaller too
    ax.tick_params(axis='both', labelsize=8)

    ax.grid(True)
    ax.legend(fontsize=7)

    # Automatically prevents labels from being cut off
    fig.tight_layout()

    plt.show()






"""
    Plot the control signals produced by the RNN.
"""

def plot_delta_angles(results):

    delta = np.array(results["delta_angles"])

    fig, ax = plt.subplots(figsize=(3.5,2.5))

    labels = ["Δ 1starm", "Δ2ndarm", "Δ3rdarm"]

    for i in range(3):
        ax.plot(
            delta[:, i],
            linewidth=2,
            label=labels[i]
        )
    # plt.show()
    ax.set_xlabel("Timestep", fontsize=9)
    ax.set_ylabel("Change in Angle", fontsize=9)
    # ax.set_title("Control Signals Produced by the RNN", fontsize=10)
    # Make the numbers on the axes smaller too
    ax.tick_params(axis='both', labelsize=8)
    
    ax.grid(True)

    ax.legend(fontsize=6,handlelength=1.2,handletextpad=0.4,borderpad=0.2,labelspacing=0.2, loc="lower right")

    # Automatically prevents labels from being cut off
    fig.tight_layout()
    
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
    # plotting_loss(all_loss)
    
    targets_list = [sample_reachable_target(segment_lengths) for _ in range(7)]
    print("\nEvaluating trained controller")

    for tar in targets_list:
        print("Target:", tar)
        print("final hand position:", arm.forward_kinematics_torch(torch.zeros(3), segment_lengths)[-1])
        results = visualize_trial(model, arm, tar, segment_lengths, num_timesteps=40)
        plot_distance(results)
        plot_delta_angles(results)
        


if __name__ == '__main__':
    main()
# print(np.array(results["delta_angles"]).shape)
    # print(np.array(results["angles"]).shape)
    # print(np.array(results["hidden"]).shape)

#correctly calculate the distance
#loss function
#initialization of the loss function
#computing the if the distance is getting smaller
#backpropagation 

#plot histogram of the final distance errors
#plot target vs final hand position
#connect each target to its final position
#plot error versus target distances from oirigin

#time varying target,moving targets, visualize activation function within hidden layers, connectivity sparse within hidden layers, initlize the weights. inhibititory weights within hidden layers. Correspondence between layers, time varying targets. Sparsiity, log normal weights and inhibitory. 

#histogram of the distribution of the weights between the layers
#distribution of the weights  before and after training of the outut layers
#positive and negative weights in the output layers. Distribution of weights  in the output layers before and after training. 