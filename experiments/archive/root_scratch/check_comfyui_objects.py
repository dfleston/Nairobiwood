#!/usr/bin/env python3
"""
Script to check available objects and models in ComfyUI.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService
import httpx


async def check_available_objects():
    """Check available objects and models in ComfyUI."""
    print("Checking available objects and models in ComfyUI...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("No active ComfyUI instance found.")
        return
    
    # Get the ComfyUI base URL
    base_url = f"http://127.0.0.1:{factory_status.get('local_comfy_port', 8188)}"
    print(f"ComfyUI URL: {base_url}")
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Get object info
            resp = await client.get(f"{base_url}/object_info")
            resp.raise_for_status()
            object_info = resp.json()
            
            # Print available nodes related to FLUX
            print("\nAvailable FLUX-related nodes:")
            for node_name, node_info in object_info.items():
                if "flux" in node_name.lower() or "FLUX" in node_name:
                    print(f"- {node_name}")
                    
            # Check for UNET loader nodes
            print("\nAvailable UNET loaders:")
            for node_name, node_info in object_info.items():
                if "unet" in node_name.lower() and "loader" in node_name.lower():
                    print(f"- {node_name}")
                    if "input" in node_info and "required" in node_info["input"]:
                        unet_inputs = node_info["input"]["required"]
                        if "unet_name" in unet_inputs:
                            print(f"  Available UNETs: {unet_inputs['unet_name'][0]}")
                            
            # Check for checkpoint loaders
            print("\nAvailable Checkpoint loaders:")
            for node_name, node_info in object_info.items():
                if "checkpoint" in node_name.lower() and "loader" in node_name.lower():
                    print(f"- {node_name}")
                    
            # Check for CLIP loaders
            print("\nAvailable CLIP loaders:")
            for node_name, node_info in object_info.items():
                if "clip" in node_name.lower() and "loader" in node_name.lower():
                    print(f"- {node_name}")
                    
    except Exception as e:
        print(f"Error checking objects: {e}")
        import traceback
        traceback.print_exc()


async def main():
    """Main function."""
    await check_available_objects()


if __name__ == "__main__":
    asyncio.run(main())