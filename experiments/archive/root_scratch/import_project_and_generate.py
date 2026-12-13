#!/usr/bin/env python3
"""
Script to import our project and generate character portraits.
"""

import asyncio
import sys
from pathlib import Path
import shutil

# Add the mcp-server to the path so we can import the modules
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService


async def import_and_generate_characters():
    """Import our project and generate character portraits."""
    print("Importing project and generating character portraits...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("No active ComfyUI instance found.")
        return
    
    try:
        # Copy our project.json to the outputs directory
        project_name = "dl_leinad_characters"
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        project_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy the project.json file
        source_project = Path(__file__).parent / "dl_leinad_project.json"
        target_project = project_dir / "project.json"
        shutil.copy2(source_project, target_project)
        print(f"Copied project.json to {target_project}")
        
        # Import the project
        print("Importing project...")
        import_result = await service.import_or_init_story_bible(
            project_name=project_name,
            story_or_bible_path=str(target_project)
        )
        print(f"Project imported: {import_result}")
        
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
    success = await import_and_generate_characters()
    if not success:
        print("Character generation failed.")
    else:
        print("Both characters DLeston and Leinad have been generated successfully!")


if __name__ == "__main__":
    asyncio.run(main())