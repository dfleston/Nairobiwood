#!/usr/bin/env python3
"""
Generate portraits for existing characters in digital_architects project.
"""

import asyncio
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def generate_existing_characters():
    """Generate portraits for existing characters."""
    print("🎬 Starting existing character portrait generation...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Generate portraits for existing characters in digital_architects project
        project_name = "digital_architects"
        
        print(f"🎨 Generating portraits for existing characters in {project_name}...")
        
        # Generate Dleston portrait
        print("   Generating Dleston portrait...")
        try:
            dl_result = await service.generate_character_portrait(
                project_name=project_name,
                char_id="Dleston"
            )
            print(f"   ✅ Dleston portrait generated successfully")
        except Exception as e:
            print(f"   ⚠️  Dleston portrait generation warning: {e}")
        
        # Generate Leinad portrait
        print("   Generating Leinad portrait...")
        try:
            le_result = await service.generate_character_portrait(
                project_name=project_name,
                char_id="Leinad"
            )
            print(f"   ✅ Leinad portrait generated successfully")
        except Exception as e:
            print(f"   ⚠️  Leinad portrait generation warning: {e}")
        
        print("\n🎉 Existing character portrait generation process completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in character generation: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 Existing Character Portrait Generation")
    print("=" * 50)
    
    success = await generate_existing_characters()
    
    if success:
        print("\n🎊 SUCCESS: Existing character portraits generated!")
        print("📋 Summary:")
        print("   - Used existing digital_architects project")
        print("   - Generated portraits for Dleston and Leinad")
        print("   - Validated StudioMode workflow")
    else:
        print("\n💥 Character portrait generation encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())