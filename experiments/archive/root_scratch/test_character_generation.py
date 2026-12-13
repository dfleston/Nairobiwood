#!/usr/bin/env python3
"""
Test script to generate DLeston and Leinad characters using Nairobiwood MCP functions.
"""

import asyncio
import json
from pathlib import Path
import sys

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService


async def create_test_project():
    """Create a test project with our characters."""
    # Create project.json
    project_data = {
        "project": {
            "id": "dl_leinad_test",
            "title": "DLeston and Leinad Test Project",
            "logline": "Test project for character generation"
        },
        "assets": {
            "characters": [
                {
                    "id": "char_d_leston",
                    "name": "DLeston",
                    "appearance": "cyberpunk hacker with neon sunglasses, wearing a worn leather jacket with digital circuit patterns, determined expression",
                    "default_wardrobe": "cyberpunk hacker attire with leather jacket and neon accessories"
                },
                {
                    "id": "char_leinad",
                    "name": "Leinad",
                    "appearance": "mysterious rogue with dark hood, intricate tattoos on visible skin, holding a glowing data crystal, intense gaze",
                    "default_wardrobe": "dark hooded cloak with tech accessories and data crystal"
                }
            ]
        }
    }
    
    return project_data


async def generate_characters():
    """Generate DLeston and Leinad characters using MCP functions."""
    print("🔍 Checking system status...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Create test project
        project_data = await create_test_project()
        project_name = "dl_leinad_test"
        
        print(f"📁 Creating project: {project_name}")
        
        # Save project.json
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        project_dir.mkdir(parents=True, exist_ok=True)
        
        project_file = project_dir / "project.json"
        project_file.write_text(json.dumps(project_data, indent=2))
        
        print("📝 Project created successfully")
        
        # Import the project
        print("📥 Importing project into Nairobiwood...")
        import_result = await service.import_or_init_story_bible(
            project_name=project_name,
            story_or_bible_path=str(project_file)
        )
        print(f"📥 Project imported: {import_result.get('status')}")
        
        # Generate DLeston character portrait
        print("🎨 Generating DLeston character portrait...")
        dl_result = await service.generate_character_portrait(
            project_name=project_name,
            char_id="char_d_leston"
        )
        print(f"✅ DLeston portrait generated: {dl_result.get('status', 'completed')}")
        
        # Generate Leinad character portrait
        print("🎨 Generating Leinad character portrait...")
        le_result = await service.generate_character_portrait(
            project_name=project_name,
            char_id="char_leinad"
        )
        print(f"✅ Leinad portrait generated: {le_result.get('status', 'completed')}")
        
        print("\n🎉 Character generation completed successfully!")
        print(f"📂 Output location: {project_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Error generating characters: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🚀 Starting DLeston and Leinad character generation test...")
    print("=" * 60)
    
    success = await generate_characters()
    
    if success:
        print("\n🎊 SUCCESS: Both characters have been generated!")
    else:
        print("\n💥 FAILED: Character generation encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())