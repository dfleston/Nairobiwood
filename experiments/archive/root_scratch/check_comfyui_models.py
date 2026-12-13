#!/usr/bin/env python3
"""
Script to check available models in ComfyUI.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.comfy_client import ComfyUIClient


async def check_available_models():
    """Check available models in ComfyUI."""
    print("Checking available models in ComfyUI...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("No active ComfyUI instance found.")
        return
    
    # Initialize ComfyUI client
    comfy_client = service.comfy
    
    try:
        # Get system stats
        stats = await comfy_client.system_stats()
        print("System stats:")
        print(json.dumps(stats, indent=2))
        
        # Look for available models
        if "devices" in stats:
            for device in stats["devices"]:
                if "models" in device:
                    print("\nAvailable models:")
                    for model in device["models"]:
                        print(f"- {model}")
                        
    except Exception as e:
        print(f"Error checking models: {e}")
        import traceback
        traceback.print_exc()


async def main():
    """Main function."""
    await check_available_models()


if __name__ == "__main__":
    asyncio.run(main())