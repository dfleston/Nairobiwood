#!/usr/bin/env python3
"""
Generate new DLeston and Leinad characters using Nairobiwood MCP functions.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "mcp-server" / "src"))

from comfy_factory_mcp.service import FactoryService


async def create_character_project():
    """Create a project for our new characters."""
    # Create project.json for new characters
    project_data = {
        "project": {
            "id": "new_dl_leinad_chars",
            "title": "New DLeston and Leinad Characters",
            "logline": "Generated characters using FLUX model"
        },
        "assets": {
            "characters": [
                {
                    "id": "char_new_d_leston",
                    "name": "DLeston",
                    "appearance": "cyberpunk hacker with neon sunglasses, wearing a worn leather jacket with digital circuit patterns, determined expression",
                    "default_wardrobe": "cyberpunk hacker attire with leather jacket and neon accessories"
                },
                {
                    "id": "char_new_leinad",
                    "name": "Leinad",
                    "appearance": "mysterious rogue with dark hood, intricate tattoos on visible skin, holding a glowing data crystal, intense gaze",
                    "default_wardrobe": "dark hooded cloak with tech accessories and data crystal"
                }
            ]
        }
    }
    
    return project_data


async def generate_new_characters():
    """Generate new DLeston and Leinad characters."""
    print("🚀 Starting new character generation...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Create project for new characters
        project_data = await create_character_project()
        project_name = "new_dl_leinad_chars"
        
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
        
        # Generate new DLeston character portrait
        print("🎨 Generating new DLeston character portrait...")
        dl_result = await service.generate_character_portrait(
            project_name=project_name,
            char_id="char_new_d_leston"
        )
        print(f"✅ New DLeston portrait generated: {dl_result.get('status', 'completed')}")
        
        # Generate new Leinad character portrait
        print("🎨 Generating new Leinad character portrait...")
        le_result = await service.generate_character_portrait(
            project_name=project_name,
            char_id="char_new_leinad"
        )
        print(f"✅ New Leinad portrait generated: {le_result.get('status', 'completed')}")
        
        print("\n🎉 New character generation completed successfully!")
        print(f"📂 Output location: {project_dir}")
        print(f"🖼️  Character portraits saved in: {project_dir}/characters/")
        return True
        
    except Exception as e:
        print(f"❌ Error generating new characters: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 Generating New DLeston and Leinad Characters")
    print("=" * 60)
    
    success = await generate_new_characters()
    
    if success:
        print("\n🎊 SUCCESS: New characters DLeston and Leinad have been generated!")
        print("📋 Summary:")
        print("   - Character: DLeston (cyberpunk hacker)")
        print("   - Character: Leinad (mysterious rogue)")
        print("   - Method: FLUX.1-dev model generation")
        print("   - Location: ~/ComfyFactory/outputs/new_dl_leinad_chars/characters/")
    else:
        print("\n💥 FAILED: New character generation encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())