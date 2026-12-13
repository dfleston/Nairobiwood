#!/usr/bin/env python3
"""
Script to check available Vast.ai pods and create character images using FLUX.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.cloud_providers import VastAIProvider
from comfy_factory_mcp.config import FactorySettings


async def check_available_pods():
    """Check available Vast.ai pods."""
    print("Checking available Vast.ai pods...")
    
    # Load settings from environment
    settings = FactorySettings()
    
    # Get Vast.ai API key
    vast_api_key = settings.resolved_vast_api_key()
    if not vast_api_key:
        print("Error: VAST_API_KEY not found in environment")
        return
    
    # Initialize VastAIProvider
    provider = VastAIProvider(vast_api_key)
    
    try:
        # Find best GPU based on default criteria
        gpu = await provider.find_best_gpu()
        print("Best available GPU:")
        print(json.dumps(gpu, indent=2))
        
        # List backup candidates
        backup_candidates = gpu.get("backup_candidates", [])
        if backup_candidates:
            print("\nBackup candidates:")
            for i, candidate in enumerate(backup_candidates):
                print(f"{i+1}. {candidate}")
                
        return gpu
    except Exception as e:
        print(f"Error checking available pods: {e}")
        return None


async def main():
    """Main function."""
    gpu = await check_available_pods()
    if gpu:
        print("\nSuccessfully retrieved available pod information.")
    else:
        print("\nFailed to retrieve pod information.")


if __name__ == "__main__":
    asyncio.run(main())