import torch
import os
from init_global_model import CovidCNN

def federated_average(weights_folder="clients_weights/"):
    weight_files = [f for f in os.listdir(weights_folder) if f.endswith('.pth')]
    if not weight_files: return None

    # Load all models
    all_weights = [torch.load(os.path.join(weights_folder, f)) for f in weight_files]
    avg_weights = all_weights[0].copy()

    # Sum and Average
    for key in avg_weights.keys():
        for i in range(1, len(all_weights)):
            avg_weights[key] += all_weights[i][key]
        avg_weights[key] = torch.div(avg_weights[key], len(all_weights))

    torch.save(avg_weights, "global_model.pth")
    return len(weight_files)