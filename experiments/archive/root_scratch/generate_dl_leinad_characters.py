#!/usr/bin/env python3
"""
Script to generate DLeston and Leinad characters using the built-in character portrait generator.
"""

import asyncio
import sys
from pathlib import Path

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService


async def generate_characters():
    """Generate DLeston and Leinad characters."""
    print("Generating DLeston and Leinad characters...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("No active ComfyUI instance found.")
        return
    
    # Create a test project for our characters
    project_name = "dl_leinad_characters"
    
    try:
        # Generate DLeston character portrait
        print("Generating DLeston character portrait...")
        dl_result = await service.generate_character_portrait(
            project_name=project_name,
            char_id="char_d_leston"
        )
        print(f"DLeston portrait generated: {dl_result}")
        
        # Generate Leinad character portrait
        print("Generating Leinad character portrait...")
        le_result = await service.generate_character_portrait(
            project_name=project_name,
            char_id="char_leinad"
        )
        print(f"Leinad portrait generated: {le_result}")
        
        print("Character generation completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error generating characters: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    success = await generate_characters()
    if not success:
        print("Character generation failed.")
    else:
        print("Both characters DLeston and Leinad have been generated successfully!")


if __name__ == "__main__":
    asyncio.run(main())