import argparse
import json
import glob
import os
from pathlib import Path
from typing import Optional, Tuple, Union, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from transformers import AutoProcessor, PreTrainedTokenizer

# Import MLX LM and VLM components
# Assuming running from mlx-lm root
from mlx_lm.models import nemotron_h
from mlx_vlm.models.qwen2_5_vl import vision
from mlx_vlm.utils import load_config, load_image, process_image, generate

class VisionProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Based on typical projection layers, likely a MLP
        # expected keys from typical detailed inspection: model.0.weight, model.0.bias, model.2.weight, ...
        # logic will be dynamic based on loaded weights if possible, or we define structure based on config
        
        self.depth = 2 # Default for simple MLP usually
        # We will load weights dynamically
        self.layers = []

    def load_weights(self, weights):
        # Infer structure from weights
        # E.g. model.0.weight, model.0.bias, model.2.weight -> Linear, GELU, Linear
        pass 
        # For now, let's assume a standard MLP structure if we can't infer
        # But wait, MLX NN modules need to be defined *before* loading weights usually.
        # Let's use a generic implementation that creates layers on the fly or just use the keys?
        # Actually, for VLM projections, it's often: Linear -> Act -> Linear
        # Inspecting keys in verified script will confirm.
        # For Sarvam, let's assume it matches the config hidden sizes.
        
        # Placeholder: We will define the layers in __init__ if we knew the shapes.
        # Since we don't know shapes yet without running the conversion, 
        # we'll implement a flexible container.
        pass

class SarvamVisionProjection(nn.Module):
    def __init__(self, vision_config, text_config):
        super().__init__()
        # Typically maps vision_hidden_size to text_hidden_size
        self.vision_dim = vision_config['out_hidden_size'] # or hidden_size
        self.text_dim = text_config['hidden_size']
        
        # Hardcoded based on common architectures (e.g. LLaVA MLP)
        # model.0 = Linear
        # model.1 = Act
        # model.2 = Linear
        
        # We'll just define the specific layers usually found
        self.model = nn.Sequential(
            nn.Linear(self.vision_dim, self.text_dim),
            nn.GELU(),
            nn.Linear(self.text_dim, self.text_dim)
        )

    def __call__(self, x):
        return self.model(x)

class LanguageModel(nemotron_h.Model):
    def __init__(self, config: nemotron_h.ModelArgs):
        super().__init__(config)

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        cache: Optional[List[mx.array]] = None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.backbone.embeddings(input_ids)
        
        # Pass to backbone
        out = self.backbone(inputs_embeds, cache=cache, **kwargs) # Modified nemotron_h might typically expect input_ids
        # Need to check if nemotron_h.NemotronHModel.__call__ accepts embeddings directly.
        # Checking nemotron_h.py:
        # class NemotronHModel(nn.Module):
        #     def __call__(self, inputs, cache=None):
        #         hidden_states = self.embeddings(inputs) 
        # It takes `inputs` and calls `self.embeddings(inputs)`.
        # So we need to subclasses NemotronHModel too to bypass embeddings if we pass embeddings!
        
        # Wait, nemotron_h.py code I viewed:
        # call(self, inputs, cache=None):
        #    hidden_states = self.embeddings(inputs)
        
        # I need to patch NemotronHModel or override it.
        # Since I cannot easily patch the inner class `backbone` of `LanguageModel` without reconstructing it,
        # I'll define a VLM-compatible Backbone here.
        return self.lm_head(out)

# Redefining VLM compatible backbones
class VLMCompatibleNemotronHModel(nemotron_h.NemotronHModel):
    def __call__(self, inputs: mx.array, inputs_embeds: Optional[mx.array] = None, cache: Optional[any] = None):
        if inputs_embeds is None:
            hidden_states = self.embeddings(inputs)
        else:
            hidden_states = inputs_embeds
            
        if cache is None:
            cache = [None] * len(self.layers)
            
        # Logic from original nemotron_h.py
        attn_mask = nemotron_h.create_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = nemotron_h.create_ssm_mask(hidden_states, cache[self.ssm_idx])

        cache_counter = 0
        for layer in self.layers:
            if layer.block_type == "M" or layer.block_type == "*":
                c = cache[cache_counter]
                cache_counter += 1
            else:
                c = None

            if layer.block_type == "*":
                mask = attn_mask
            else:
                mask = ssm_mask
            hidden_states = layer(hidden_states, mask=mask, cache=c)

        return self.norm_f(hidden_states)

class VLMLanguageModel(nemotron_h.Model):
    def __init__(self, config: nemotron_h.ModelArgs):
        super().__init__(config)
        # Swap backbone
        self.backbone = VLMCompatibleNemotronHModel(config)
    
    def __call__(self, input_ids: mx.array = None, inputs_embeds: mx.array = None, cache: any = None, **kwargs):
        out = self.backbone(input_ids, inputs_embeds=inputs_embeds, cache=cache)
        return self.lm_head(out)

class Model(nn.Module):
    def __init__(self, config_folder: Path):
        super().__init__()
        
        # Load configs
        with open(config_folder / "config.json", "r") as f:
            main_config = json.load(f)
        
        with open(config_folder / "vision_encoder/config.json", "r") as f:
            vision_config_dict = json.load(f)
            
        # Initialize Vision Model
        self.vision_config = vision.VisionConfig.from_dict(vision_config_dict)
        self.vision_tower = vision.VisionModel(self.vision_config)
        
        # Initialize Language Model
        # Map config keys if necessary
        text_config_dict = main_config['llm_config']
        # nemotron_h args expects dict
        self.text_config = nemotron_h.ModelArgs.from_dict(text_config_dict)
        self.language_model = VLMLanguageModel(self.text_config)
        self.config = self.text_config # Compatible for generate utils?
        
        # Initialize Projection
        # Check projection config or weights? 
        # We will initialize a generic sequential and load weights later
        # Assuming simple MLP: Vision Dim -> Text Dim
        self.vision_projection = nn.Sequential(
            nn.Linear(self.vision_config.out_hidden_size, self.text_config.hidden_size),
            nn.GELU(),
            nn.Linear(self.text_config.hidden_size, self.text_config.hidden_size)
        )
        
    def get_input_embeddings(self, input_ids, pixel_values=None, **kwargs):
        if pixel_values is None:
             return self.language_model.backbone.embeddings(input_ids)
        
        # Get vision features
        # vision_tower returns features
        # Qwen2_5_VL vision tower expects grid_thw
        grid_thw = kwargs.get("grid_thw", None)
        # If grid_thw is not provided (e.g. static image size), we might need to derive it or it handles it.
        # qwen2_5_vl.py handles it.
        
        # For simplicity, if grid_thw missing, let's assume 1 batch, 1 image, standard size?
        # Qwen2.5 VL usually requires grid information for 3D ro-PE.
        
        vision_outputs = self.vision_tower(pixel_values, grid_thw=grid_thw)
        
        # Project
        image_features = self.vision_projection(vision_outputs)
        
        # Merge - simpler merge strategy for now: Prepend? Or replace placeholders?
        # Sarvam likely uses placeholders.
        # config.json: "image_token": "<image_soft_token>", "image_token_id": 8
        
        # Simplified merge logic
        inputs_embeds = self.language_model.backbone.embeddings(input_ids)
        
        # Find image token indices
        # This is a basic implementation of replacement
        # We replace the embedding at image_token_id with image_features
        # Constraint: The number of image tokens in prompt MUST match number of visual tokens
        
        # TODO: A robust merge function is needed here.
        # For now, let's assume the user prompt sets up the correct number of tokens 
        # OR we just implement basic replacement if we can match counts.
        
        return inputs_embeds # Placeholder if we don't fully implement merge yet

    def __call__(self, input_ids, pixel_values=None, **kwargs):
        inputs_embeds = self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return self.language_model(inputs_embeds=inputs_embeds, **kwargs)

def load_sarvam_model(model_path):
    path = Path(model_path)
    model = Model(path)
    
    weights = {}
    
    # Load LLM weights
    for f in glob.glob(str(path / "language_model/*.safetensors")):
        weights.update(mx.load(f))
        
    # Load Vision weights
    # Assuming they are in vision_encoder/*.safetensors
    # And we need to remap keys to match self.vision_tower
    vision_weights = {}
    for f in glob.glob(str(path / "vision_encoder/*.safetensors")):
        vision_weights.update(mx.load(f))
    
    # We might need key remapping for vision tower if the saved names differ from Qwen2.5 implementation expectations
    # Qwen2.5 VL implementation in mlx-vlm expects keys starting with...
    # Let's inspect weights if possible, but standard loading:
    # keys usually: "patch_embed...", "blocks...", "merger..."
    weights.update(vision_weights)

    # Load Projection weights
    # Try converted safetensors
    proj_path = path / "vision_projection.safetensors"
    if proj_path.exists():
        proj_weights = mx.load(str(proj_path))
        # Remap projection weights to self.vision_projection
        # self.vision_projection is Sequential: 0, 1, 2
        # saved weights are likely: model.0.weight, model.2.weight
        new_proj_weights = {}
        for k, v in proj_weights.items():
            # example: model.0.weight -> vision_projection.layers.0.weight
            new_key = "vision_projection." + k.replace("model.", "layers.")
            new_proj_weights[new_key] = v
        weights.update(new_proj_weights)
    else:
        print("Warning: vision_projection.safetensors not found. Projection weights not loaded.")

    model.load_weights(list(weights.items()), strict=False)
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sarvam Vision Inference")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="Describe this image.")
    args = parser.parse_args()
    
    model = load_sarvam_model(args.model)
    print("Model loaded.")
    
    # TODO: Tokenizer and Processor setup
    # TODO: Image processing
    # TODO: Generation loop
