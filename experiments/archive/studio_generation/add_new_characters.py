#!/usr/bin/env python3
"""
Add new DLeston and Leinad characters to existing digital_architects project.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def add_new_characters():
    """Add new characters to existing project."""
    print("🎬 Starting new character addition...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Add our new characters to the existing digital_architects project
        project_name = "digital_architects"
        
        print(f"📝 Adding new characters to {project_name} project...")
        
        # First, let's check the current project structure
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        project_file = project_dir / "project.json"
        
        if not project_file.exists():
            print(f"❌ Project file not found: {project_file}")
            return False
            
        # Load existing project
        with open(project_file, 'r') as f:
            project_data = json.load(f)
        
        # Add our new characters to the project
        new_characters = [
            {
                "id": "char_new_dl_leston",
                "name": "DLeston",
                "casting": {
                    "nairobiwood": {
                        "mode": "kontext_portrait",
                        "trigger_word": "dl_leston_style"
                    }
                },
                "appearance": "cyberpunk hacker with neon sunglasses, wearing a worn leather jacket with digital circuit patterns, determined expression",
                "default_wardrobe": "cyberpunk hacker attire with leather jacket and neon accessories"
            },
            {
                "id": "char_new_leinad",
                "name": "Leinad",
                "casting": {
                    "nairobiwood": {
                        "mode": "kontext_portrait", 
                        "trigger_word": "leinad_style"
                    }
                },
                "appearance": "mysterious rogue with dark hood, intricate tattoos on visible skin, holding a glowing data crystal, intense gaze",
                "default_wardrobe": "dark hooded cloak with tech accessories and data crystal"
            }
        ]
        
        # Add new characters to the project data
        for character in new_characters:
            project_data["assets"]["characters"].append(character)
        
        # Save updated project
        with open(project_file, 'w') as f:
            json.dump(project_data, f, indent=2)
        
        print("📝 New characters added to project successfully")
        print(f"📂 Updated project location: {project_dir}")
        return True
        
    except Exception as e:
        print(f"❌ Error in character addition: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 New Character Addition")
    print("=" * 30)
    
    success = await add_new_characters()
    
    if success:
        print("\n🎊 SUCCESS: New characters added to project!")
        print("📋 Next step: Run generate_portraits.py to create portraits")
    else:
        print("\n💥 Character addition encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())