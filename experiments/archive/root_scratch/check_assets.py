#!/usr/bin/env python3
"""
Check local assets using Nairobiwood MCP functions.
"""

import asyncio
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService


async def check_assets():
    """Check local assets."""
    print("🔍 Checking local assets...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # List local assets
    assets = await service.list_local_assets()
    
    print("📊 Local Assets:")
    print(f"  Characters: {len(assets.get('characters', []))}")
    print(f"  Datasets: {len(assets.get('datasets', []))}")
    print(f"  Projects: {len(assets.get('projects', []))}")
    
    # Print characters
    print("\n👥 Characters:")
    for character in assets.get('characters', [])[:5]:  # Show first 5
        print(f"  - {character.get('name', 'Unknown')}")
        if character.get('lora_files'):
            print(f"    LoRAs: {character['lora_files']}")
    
    # Print projects
    print("\n📁 Projects:")
    for project in assets.get('projects', [])[:5]:  # Show first 5
        print(f"  - {project.get('project_name', 'Unknown')}")


if __name__ == "__main__":
    asyncio.run(check_assets())