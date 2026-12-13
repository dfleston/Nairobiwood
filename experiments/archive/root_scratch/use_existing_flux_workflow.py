#!/usr/bin/env python3
"""
Script to use the existing FLUX workflow to generate character images.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.comfy_client import ComfyUIClient


async def modify_flux_workflow(character_name, prompt_description):
    """Modify the existing FLUX workflow for character generation."""
    # Load the existing flux workflow
    workflows_dir = Path(__file__).parent / "experiments" / "ltx23-phase0" / "workflows"
    flux_workflow_path = workflows_dir / "flux_kontext_panel_api.json"
    
    if not flux_workflow_path.exists():
        print(f"FLUX workflow not found at: {flux_workflow_path}")
        return None
    
    # Load the workflow
    workflow = json.loads(flux_workflow_path.read_text())
    
    # Fix the UNET model name to one that exists
    if "1" in workflow and "inputs" in workflow["1"]:
        workflow["1"]["inputs"]["unet_name"] = "flux1-dev-fp8.safetensors"
    
    # Remove the LoraLoader node (node 4) since we don't have the required LoRA files
    if "4" in workflow:
        del workflow["4"]
        # Reconnect nodes that were connected to the LoraLoader
        # Connect node 7 (CLIPTextEncode) directly to node 2 (DualCLIPLoader)
        if "7" in workflow and "inputs" in workflow["7"]:
            workflow["7"]["inputs"]["clip"] = ["2", 0]
        if "10" in workflow and "inputs" in workflow["10"]:
            workflow["10"]["inputs"]["clip"] = ["2", 0]
    
    # Remove the LoadImage node (node 5) since we don't have the reference image
    if "5" in workflow:
        del workflow["5"]
        # Remove the VAEEncode node (node 6) since we're not using reference image
        if "6" in workflow:
            del workflow["6"]
        # Remove the ReferenceLatent node (node 8) since we're not using reference image
        if "8" in workflow:
            del workflow["8"]
        # Connect the CLIPTextEncode directly to FluxGuidance
        if "9" in workflow and "inputs" in workflow["9"]:
            workflow["9"]["inputs"]["conditioning"] = ["7", 0]
    
    # Update the positive prompt (node 7)
    if "7" in workflow and "inputs" in workflow["7"]:
        workflow["7"]["inputs"]["text"] = f"{character_name}, {prompt_description}, detailed portrait, high quality, sharp focus, studio lighting"
    
    # Update the negative prompt (node 10)
    if "10" in workflow and "inputs" in workflow["10"]:
        workflow["10"]["inputs"]["text"] = "blurry, deformed, ugly, bad anatomy, bad proportions, duplicate, low quality, blur, oversaturated"
    
    # Update the seed (node 12) to make it unique for each character
    if "12" in workflow and "inputs" in workflow["12"]:
        workflow["12"]["inputs"]["seed"] = abs(hash(character_name)) % 1000000
    
    # Update the save image filename prefix (node 14)
    if "14" in workflow and "inputs" in workflow["14"]:
        workflow["14"]["inputs"]["filename_prefix"] = f"flux_character_{character_name.lower()}"
    
    # Change latent image size to a standard portrait size
    if "11" in workflow and "inputs" in workflow["11"]:
        workflow["11"]["inputs"]["width"] = 1024
        workflow["11"]["inputs"]["height"] = 1024
    
    return workflow


async def generate_character_with_flux(character_name, prompt_description):
    """Generate a character using the modified FLUX workflow."""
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
        # Modify the workflow
        workflow = await modify_flux_workflow(character_name, prompt_description)
        if not workflow:
            return None
        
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