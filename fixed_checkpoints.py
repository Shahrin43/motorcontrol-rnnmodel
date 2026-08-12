import random
from turtle import color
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


"""
Returns a list of `num_checkpoints` points evenly spaced on the
straight line from start_hand_pos to target, ending at target itself.
""" 


def generate_straight_line_checkpoints(start_hand_pos, target, num_checkpoints):
    checkpoints = []
    for i in range(1, num_checkpoints + 1):
        frac = i / num_checkpoints
        cp = start_hand_pos + frac * (target - start_hand_pos)
        checkpoints.append(cp)
    return checkpoints


"""
checkpoints: list/tensor of waypoints, checkpoints[-1] == final target
Returns (active_target, updated_idx)
"""

def get_active_target(checkpoints, current_idx, hand_pos, threshold=0.15):
    active_target = checkpoints[current_idx]
    #changing 
    dist_to_active = torch.linalg.vector_norm(hand_pos - active_target)
    if dist_to_active < threshold and current_idx < len(checkpoints) - 1:
        current_idx += 1
        active_target = checkpoints[current_idx]
    return active_target, current_idx


#new training loop -------------

def training(model, arm, segment_lengths,grad_history, weight_history, diag_history, num_timesteps=60):
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    recent_loss = [] 
    all_loss1 = []
    for episode in range(20000):
        angles = torch.zeros(3, requires_grad=False)
        hidden = torch.zeros(1, 1, 128) 
        episode_loss = 0.0 
        target = sample_reachable_target(segment_lengths)
        start_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
        checkpoints = generate_straight_line_checkpoints(start_hand_pos, target, num_checkpoints=4)
        path_length = 0.0
        current_idx = 0
        
        #  Include start_hand_pos so the full ideal path length is accurately measured
        full_path_nodes = [start_hand_pos] + checkpoints
        ideal_path_length = sum(torch.linalg.vector_norm(full_path_nodes[i+1] - full_path_nodes[i]).item() for i in range(len(full_path_nodes) - 1))
        episode_delta_mags = []  # To track the magnitude of delta_angles for each step
        episode_hidden_norms = []  # To track the norm of the hidden state for each
        
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            # Switch checkpoints dynamically
            active_target, current_idx = get_active_target(checkpoints, current_idx, hand_pos)
            rnn_input = torch.cat([angles, hand_pos, active_target])
            delta_angles, hidden = model(rnn_input.view(1, 1, 7), hidden)
            episode_delta_mags.append(torch.norm(delta_angles).item())
            episode_hidden_norms.append(torch.norm(hidden).item())
            angles = angles + delta_angles.view(3)
            positions = arm.forward_kinematics_torch(angles, segment_lengths)
            finalhand_pos = positions[-1]
            
            # Remove .item() here so PyTorch can optimize path efficiency
            step_dist = torch.linalg.vector_norm(finalhand_pos.flatten() - hand_pos.flatten())
            path_length = path_length + step_dist
            
            #change
            # dist_to_target = torch.linalg.vector_norm(finalhand_pos - target).item()
            dist_to_active = torch.norm(finalhand_pos - active_target)

            #weight change
            # weight = (t + 1) / checkpoints.__len__()  # weight increases linearly from 1/num_timesteps to 1
            checkpoint_progress = (current_idx + 1) / len(checkpoints)
            weight = checkpoint_progress ** 0.7 +0.3 
            #change
            # episode_loss += weight * (((active_target.flatten() - finalhand_pos.flatten()) ** 2).mean())
            control_penalty = 0.001 * torch.sum(delta_angles ** 2)
            episode_loss += (weight * ((active_target - finalhand_pos) ** 2).mean() + control_penalty)

            # if current_idx == len(checkpoints) - 1 and dist_to_active <= 0.05:
            #     break

            delta_penalty = (delta_angles ** 2).mean()
            if current_idx == len(checkpoints) - 1:
                loss += 0.2 * delta_penalty


        # --- new: log one summary value per episode ---
        diag_history['final_dist'].append(dist_to_active.item())
        diag_history['checkpoints_reached'].append(current_idx)          # 0..3, how far it got
        diag_history['final_step'].append(t)                              # how many steps it took
        diag_history['mean_delta_mag'].append(np.mean(episode_delta_mags))
        diag_history['final_hidden_norm'].append(episode_hidden_norms[-1])
        loss = (episode_loss / (t + 1)) 
        optimizer.zero_grad()
        loss.backward()
        #for plotting the gradient over time and weight changes over time
        grad_history['rnn_ih_grad'].append(model.rnn.weight_ih_l0.grad.norm().item())
        grad_history['rnn_hh_grad'].append(model.rnn.weight_hh_l0.grad.norm().item())
        grad_history['output_grad'].append(model.output_layer.weight.grad.norm().item())
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        #weight after optimizer runs
        weight_history['rnn_ih_weight'].append(model.rnn.weight_ih_l0.norm().item())
        weight_history['rnn_hh_weight'].append(model.rnn.weight_hh_l0.norm().item())
        weight_history['output_weight'].append(model.output_layer.weight.norm().item())
        

        optimizer.step()
        
        all_loss1.append(loss.item())
        np.save('checkpoint_model_loss.npy', np.array(all_loss1))
        recent_loss.append(loss.item())
        
        if episode % 100 == 0:
            avg_loss = sum(recent_loss) / len(recent_loss)
            print(f"Episode {episode}, Average Loss: {avg_loss:.4f} | Grad Norm: {total_norm:.4f}")
            recent_loss = [] 
            
    return all_loss1

def plotting_loss(all_loss1):
    block_size = 1000

    mean_loss = []
    episode_numbers = []

    for i in range(0, len(all_loss1), block_size):
        block = all_loss1[i:i + block_size]
        mean_loss.append(np.mean(block))
        episode_numbers.append(i + len(block))

    fig, ax = plt.subplots(figsize=(3.5, 3.5))

    ax.plot(episode_numbers, mean_loss, marker='o', linewidth=2,color='green',
            label=f'Average Loss per {block_size} Episodes')

    ax.legend(fontsize=6,handlelength=1.2, borderpad=0.2,labelspacing=0.1)
    ax.set_title("Average Training Loss Over Time", fontsize=12, fontweight='bold')
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Average Loss")
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.show()  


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



def visualize_trial(model, arm, target, segment_lengths,checkpoints = None, num_timesteps=60):
    angles = torch.zeros(3, requires_grad=False)
    start_hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
    checkpoints = generate_straight_line_checkpoints(start_hand_pos, target, 4)
    hidden = torch.zeros(1, 1, 128)
    delta_history = []
    angle_history = []
    distance_history = []
    hidden_history =[]
    all_positions = []
    checkpoint_history = []
    checkpoint_index_history = []
    current_idx = 0 
    with torch.no_grad():
        for t in range(num_timesteps):
            hand_pos = arm.forward_kinematics_torch(angles, segment_lengths)[-1]
            active_target, current_idx = get_active_target(checkpoints, current_idx, hand_pos) if checkpoints is not None else (target, 0)
            # input_vec = torch.cat([angles, hand_pos, target]).view(1, 1, 7)
            rnn_input = torch.cat([angles, hand_pos, active_target])
            if checkpoints is not None:
                checkpoint_history.append(current_idx)
            # delta_angles, hidden = model(input_vec, hidden)
            delta_angles, hidden = model(rnn_input.view(1, 1, 7), hidden)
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
                torch.norm(final_hand_pos - active_target).item())
            
            # if torch.norm(final_hand_pos - target).item() <= 0.03:
            #     break
            dist_to_active = torch.norm(final_hand_pos - active_target)

            # if current_idx == len(checkpoints) - 1 and dist_to_active <= 0.05:
            #     break



            print(f"Step {t}")
            print(f"Current checkpoint: {current_idx}")
            print(f"Active target: {active_target.numpy()}")
            print(f"Hand position: {hand_pos.numpy()}")
            print(f"Distance to checkpoint: {torch.norm(hand_pos - active_target):.3f}")
            print("-" * 60)
            final_positions = all_positions[-1]
            print("Final hand position:", final_hand_pos if 'final_hand_pos' in dir() else positions[-1])
            print("Distance:", torch.norm(positions[-1] - target).item())

    #  Plotting
    fig, ax = plt.subplots(figsize=(4, 4))

    # plot the hand's path over time (trace of just the endpoint)
    hand_path = np.array([pos[-1] for pos in all_positions])
    ax.plot(hand_path[:, 0], hand_path[:, 1], '--', color='gray', alpha=0.5, label='Hand trajectory')

    #plotting checkpoints if they exist
    if checkpoints is not None:
        checkpoints_np = np.stack([
            cp.cpu().numpy() for cp in checkpoints
        ])

    ax.plot(checkpoints_np[:,0],checkpoints_np[:,1],'--g',linewidth=2,label='Desired trajectory')

    ax.scatter(checkpoints_np[:,0], checkpoints_np[:,1], color='green', s=60, label='Checkpoints')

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

    plt.figure(figsize=(7,4))

    plt.plot(
        range(len(distance)),
        distance,
        marker='o',
        linewidth=4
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

def plot_training_diagnostics(diag_history, block_size=1000):
    fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)

    def binned_mean(values, block_size):
        means, x = [], []
        for i in range(0, len(values), block_size):
            block = values[i:i + block_size]
            means.append(np.mean(block))
            x.append(i + len(block))
        return x, means

    x, y = binned_mean(diag_history['final_dist'], block_size)
    axes[0].plot(x, y)
    axes[0].set_ylabel("Final Distance\nto Active Target")
    axes[0].axhline(0.05, color='red', linestyle=':', label='success threshold')
    axes[0].legend()

    x, y = binned_mean(diag_history['checkpoints_reached'], block_size)
    axes[1].plot(x, y)
    axes[1].set_ylabel("Checkpoints Reached\n(of 3)")

    x, y = binned_mean(diag_history['mean_delta_mag'], block_size)
    axes[2].plot(x, y)
    axes[2].axhline(0.1, color='red', linestyle=':', label='max possible |Δ| (tanh bound)')
    axes[2].set_ylabel("Mean |Δ angle|\nper step")
    axes[2].legend()

    x, y = binned_mean(diag_history['final_hidden_norm'], block_size)
    axes[3].plot(x, y)
    axes[3].set_ylabel("Final Hidden\nState Norm")
    axes[3].set_xlabel("Training Episode")

    for ax in axes:
        ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()


def plot_checkpoint_completion_rate(diag_history, block_size=1000, num_checkpoints=3):
    """
    Plots the fraction of episodes (within each block) that reached the
    final checkpoint, binned over training. num_checkpoints should match
    len(checkpoints) - 1, i.e. the max value current_idx can take.
    """
    values = diag_history['checkpoints_reached']

    rates, x = [], []
    for i in range(0, len(values), block_size):
        block = values[i:i + block_size]
        rate = np.mean([v >= num_checkpoints for v in block])
        rates.append(rate)
        x.append(i + len(block))

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(x, rates, marker='o', markersize=2.5, linewidth=1.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training Episode")
    ax.set_ylabel(f"Fraction of episodes\nreaching final checkpoint")
    # ax.set_title("Checkpoint Completion Rate Over Training", fontsize=12, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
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

    diag_history = {
    'final_dist': [],
    'checkpoints_reached': [],
    'final_step': [],
    'mean_delta_mag': [],
    'final_hidden_norm': []
    }       
    
    model = ArmRNN(input_size=7, hidden_size=128, output_size=3)
    arm = Arm()
    segment_lengths = [1.0, 0.6, 0.8]

    #the variables belowe are called for training function
    all_loss1 = training(model, arm, segment_lengths, grad_history, weight_history,diag_history, num_timesteps=60)
    # plotting_loss(all_loss1)
    # plotting_grad(grad_history, weight_history)
    # plot_training_diagnostics(diag_history)

    targets_list = [sample_reachable_target(segment_lengths) for _ in range(7)]
    print("\nEvaluating trained controller")

    for tar in targets_list:
        print("Target:", tar)
        results = visualize_trial(model, arm, tar, segment_lengths, num_timesteps=40)
        plot_checkpoint_completion_rate(diag_history)
        plot_delta_angles(results)
        # plot_distance(results)
        # plot_joint_angles(results)
    
    


if __name__ == '__main__':
    main()






