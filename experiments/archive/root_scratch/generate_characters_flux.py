#!/usr/bin/env python3
"""
Script to generate character images using FLUX model.
Creates two characters: DLeston and Leinad.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.comfy_client import ComfyUIClient


async def generate_character_image(comfy_client, character_name, prompt_description):
    """Generate a character image using FLUX workflow."""
    print(f"Generating image for character: {character_name}")
    
    # Load the flux workflow template
    workflows_dir = Path(__file__).parent / "experiments" / "ltx23-phase0" / "workflows"
    flux_workflow_path = workflows_dir / "flux_kontext_panel_api.json"
    
    if not flux_workflow_path.exists():
        print(f"FLUX workflow not found at: {flux_workflow_path}")
        return None
        
    # Load the workflow
    workflow = json.loads(flux_workflow_path.read_text())
    
    # Modify the workflow for our character
    # Update the positive prompt (node 7)
    if "7" in workflow and "inputs" in workflow["7"]:
        workflow["7"]["inputs"]["text"] = f"{character_name}, {prompt_description}, studio turnaround view on solid pure white background"
    
    # Update the seed (node 12) to make it unique for each character
    if "12" in workflow and "inputs" in workflow["12"]:
        workflow["12"]["inputs"]["seed"] = abs(hash(character_name)) % 1000000
    
    # Update the save image filename prefix (node 14)
    if "14" in workflow and "inputs" in workflow["14"]:
        workflow["14"]["inputs"]["filename_prefix"] = f"character_{character_name.lower()}"
    
    try:
        # Queue the workflow and wait for completion
        history = await comfy_client.queue_and_wait(workflow)
        print(f"Successfully generated image for {character_name}")
        return history
    except Exception as e:
        print(f"Error generating image for {character_name}: {e}")
        return None


async def create_characters_with_flux():
    """Create two characters DLeston and Leinad using FLUX."""
    print("Creating characters DLeston and Leinad using FLUX...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("No active ComfyUI instance found. Please start a factory first.")
        print("You can start a factory with: python -m comfy_factory_mcp.cli factory_up")
        return
    
    # Initialize ComfyUI client
    comfy_client = service.comfy
    
    # Define characters and their descriptions
    characters = {
        "DLeston": "cyberpunk hacker with neon sunglasses, wearing a worn leather jacket with digital circuit patterns, determined expression",
        "Leinad": "mysterious rogue with dark hood, intricate tattoos on visible skin, holding a glowing data crystal, intense gaze"
    }
    
    # Generate images for each character
    results = {}
    for character_name, description in characters.items():
        history = await generate_character_image(comfy_client, character_name, description)
        if history:
            results[character_name] = history
            print(f"Character {character_name} created successfully!")
        else:
            print(f"Failed to create character {character_name}")
    
    return results


async def main():
    """Main function."""
    print("Starting character generation with FLUX...")
    
    try:
        results = await create_characters_with_flux()
        
        if results:
            print("\nCharacter generation completed successfully!")
            for character, history in results.items():
                print(f"- {character}: Generated successfully")
        else:
            print("\nCharacter generation failed.")
            
    except Exception as e:
        print(f"Error in main: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())