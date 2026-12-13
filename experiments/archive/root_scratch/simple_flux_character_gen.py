#!/usr/bin/env python3
"""
Simple script to generate character images using FLUX.
Creates two characters: DLeston and Leinad.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.comfy_client import ComfyUIClient


def create_basic_flux_workflow(character_name, prompt_description):
    """Create a basic FLUX workflow without problematic nodes."""
    workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "flux1-dev-fp8.safetensors",  # Using available model
                "weight_dtype": "default"
            }
        },
        "2": {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": "clip_l.safetensors",
                "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                "type": "flux",
                "device": "default"
            }
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": "ae.safetensors"
            }
        },
        "4": {
            "class_type": "CLIPTextEncode",  # Positive prompt
            "inputs": {
                "text": f"{character_name}, {prompt_description}, detailed portrait, high quality, sharp focus, studio lighting",
                "clip": ["2", 0]
            }
        },
        "5": {
            "class_type": "CLIPTextEncode",  # Negative prompt
            "inputs": {
                "text": "blurry, deformed, ugly, bad anatomy, bad proportions, duplicate, low quality, blur, oversaturated",
                "clip": ["2", 0]
            }
        },
        "6": {
            "class_type": "FluxGuidance",
            "inputs": {
                "conditioning": ["4", 0],
                "guidance": 3.5
            }
        },
        "7": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {
                "width": 1024,
                "height": 1024,
                "batch_size": 1
            }
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["6", 0],
                "negative": ["5", 0],
                "latent_image": ["7", 0],
                "seed": abs(hash(character_name)) % 1000000,
                "steps": 20,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0
            }
        },
        "9": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["8", 0],
                "vae": ["3", 0]
            }
        },
        "10": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["9", 0],
                "filename_prefix": f"flux_character_{character_name.lower()}"
            }
        }
    }
    
    return workflow


async def generate_character_with_flux(character_name, prompt_description):
    """Generate a character using FLUX."""
    print(f"Generating character: {character_name}")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("No active ComfyUI instance found.")
        return None
    
    # Initialize ComfyUI client
    comfy_client = service.comfy
    
    try:
        # Create the workflow
        workflow = create_basic_flux_workflow(character_name, prompt_description)
        
        # Queue the workflow and wait for completion
        history = await comfy_client.queue_and_wait(workflow)
        print(f"Successfully generated character {character_name}")
        return history
    except Exception as e:
        print(f"Error generating character {character_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


async def main():
    """Main function to generate DLeston and Leinad characters."""
    print("Generating characters DLeston and Leinad using FLUX...")
    
    # Define characters and their descriptions
    characters = {
        "DLeston": "cyberpunk hacker with neon sunglasses, wearing a worn leather jacket with digital circuit patterns, determined expression",
        "Leinad": "mysterious rogue with dark hood, intricate tattoos on visible skin, holding a glowing data crystal, intense gaze"
    }
    
    # Generate images for each character
    results = {}
    for character_name, description in characters.items():
        history = await generate_character_with_flux(character_name, description)
        if history:
            results[character_name] = history
            print(f"Character {character_name} created successfully!")
        else:
            print(f"Failed to create character {character_name}")
    
    if results:
        print("\nCharacter generation completed successfully!")
        for character in results.keys():
            print(f"- {character}: Generated successfully")
    else:
        print("\nCharacter generation failed.")


if __name__ == "__main__":
    asyncio.run(main())