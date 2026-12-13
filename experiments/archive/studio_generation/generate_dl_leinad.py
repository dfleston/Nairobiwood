#!/usr/bin/env python3
"""
Generate DLeston and Leinad characters using StudioMode workflow.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def create_dl_leinad_project():
    """Create StudioMode project for DLeston and Leinad."""
    # Load the story configuration
    story_file = Path(__file__).parent / "dl_leinad_story.json"
    with open(story_file, 'r') as f:
        story_data = json.load(f)
    
    project_name = story_data["project_name"]
    
    # Create project structure
    project_data = {
        "project": {
            "id": project_name,
            "title": story_data["title"],
            "logline": "Generated characters using FLUX model via StudioMode"
        },
        "assets": {
            "characters": []
        }
    }
    
    # Convert characters to StudioMode format
    for character in story_data["characters"]:
        studio_char = {
            "id": character["id"],
            "name": character["name"],
            "casting": {
                "nairobiwood": {
                    "mode": "kontext_portrait",
                    "trigger_word": character.get("trigger_word", character["name"].lower()),
                    "lora_name": character.get("name", character["id"])
                }
            },
            "appearance": character["appearance"],
            "default_wardrobe": character.get("default_wardrobe", character["appearance"]),
            "reference_photos": []
        }
        project_data["assets"]["characters"].append(studio_char)
    
    return project_data, project_name


async def generate_characters():
    """Generate DLeston and Leinad characters."""
    print("🎬 Starting DLeston and Leinad character generation...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Create StudioMode project
        project_data, project_name = await create_dl_leinad_project()
        
        print(f"📁 Creating StudioMode project: {project_name}")
        
        # Save project.json
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        project_dir.mkdir(parents=True, exist_ok=True)
        
        project_file = project_dir / "project.json"
        with open(project_file, 'w') as f:
            json.dump(project_data, f, indent=2)
        
        print("📝 StudioMode project created successfully")
        
        # Import the project using StudioMode
        print("📥 Importing project into StudioMode...")
        import_result = await service.import_or_init_story_bible(
            project_name=project_name,
            story_or_bible_path=str(project_file)
        )
        print(f"📥 Project imported: {import_result.get('status')}")
        
        # Generate character portraits
        print("🎨 Generating character portraits...")
        
        # Generate DLeston portrait
        print("   Generating DLeston portrait...")
        try:
            dl_result = await service.generate_character_portrait(
                project_name=project_name,
                char_id="char_dl_leston"
            )
            print(f"   ✅ DLeston portrait generated successfully")
        except Exception as e:
            print(f"   ⚠️  DLeston portrait generation warning: {e}")
        
        # Generate Leinad portrait
        print("   Generating Leinad portrait...")
        try:
            le_result = await service.generate_character_portrait(
                project_name=project_name,
                char_id="char_leinad"
            )
            print(f"   ✅ Leinad portrait generated successfully")
        except Exception as e:
            print(f"   ⚠️  Leinad portrait generation warning: {e}")
        
        print("\n🎉 Character generation process completed!")
        print(f"📂 Output location: {project_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Error in character generation: {e}")
        import traceback
        traceback.print_exc()
        return False