import numpy as np
import matplotlib.pyplot as plt
import torch


class Arm:
    def __init__(self):
        pass

    # fig = plt.figure(figsize=(12, 8))
    # ax = fig.add_subplot(projection='3d')
    
    def forward_kinematics_torch(self, angles, segment_lengths):
        # segments= 3, joints = 4 
        num_segments = len(segment_lengths)
        positions = torch.zeros(num_segments + 1, 2) 
        
        # Cumulative sum of angles for absolute orientation
        cumulative_angles = torch.cumsum(angles, dim=0)
        
        # Loop through each segment to calculate joint positions
        for i in range(num_segments):
            positions[i + 1, 0] = positions[i, 0] + segment_lengths[i] * torch.cos(cumulative_angles[i])
            positions[i + 1, 1] = positions[i, 1] + segment_lengths[i] * torch.sin(cumulative_angles[i])
            
        return positions

# 'plotting the arm'
# fig = plt.figure(figsize=(12, 8))
# ax = fig.add_subplot()
# ax.set_aspect('equal')

# segment_lengths = [1.0, 1.0, 1.5]
# angles = [np.pi/4, np.pi/4, np.pi/4]  #  45 degrees angles
# arm = Arm()

def sample_reachable_target(segment_lengths):
    max_reach = sum(segment_lengths)
    angle = torch.rand(1).item() * 2 * torch.pi
    distance = torch.rand(1).item() * max_reach
    target_x = distance * torch.cos(torch.tensor(angle))
    target_y = distance * torch.sin(torch.tensor(angle))
    return torch.tensor([target_x, target_y])


# print(arm.forward_kinematics_torch(torch.tensor(angles), segment_lengths))  # should print the positions of the joints

# #plotting the arm to see if it looks right
# positions = arm.forward_kinematics_torch(torch.tensor(angles), segment_lengths)
# ax.plot(positions[:, 0], positions[:, 1], marker='o')
# ax.scatter(positions[:, 0], positions[:, 1], color='red')
# plt.show()

