import torch
import glob
import os
from safetensors.torch import save_file

def convert_projection(model_path):
    print(f"Scanning {model_path} for projection weights...")
    
    # Check for vision_projection.pt
    pt_path = os.path.join(model_path, "vision_projection.pt")
    bin_path = os.path.join(model_path, "vision_projection", "pytorch_model.bin")
    
    weights = {}
    
    if os.path.exists(pt_path):
        print(f"Loading {pt_path}...")
        pt_weights = torch.load(pt_path, map_location="cpu")
        weights.update(pt_weights)
    elif os.path.exists(bin_path):
        print(f"Loading {bin_path}...")
        bin_weights = torch.load(bin_path, map_location="cpu")
        weights.update(bin_weights)
    else:
        print("No vision projection weights found (.pt or .bin)")
        return
        
    print(f"Found {len(weights)} keys in projection weights.")
    for k, v in weights.items():
        print(f"  {k}: {v.shape}")

    # Save to safetensors
    output_path = os.path.join(model_path, "vision_projection.safetensors")
    print(f"Saving to {output_path}...")
    save_file(weights, output_path)
    print("Done.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Convert vision projection weights to SafeTensors")
    parser.add_argument("--model_path", type=str, default="final-ckpt-reorganized", help="Path to the model directory")
    args = parser.parse_args()
    
    convert_projection(args.model_path)
