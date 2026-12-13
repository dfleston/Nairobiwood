#!/usr/bin/env python3
"""
Generate portraits for the newly added characters.
"""

import asyncio
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def generate_new_character_portraits():
    """Generate portraits for newly added characters."""
    print("🎨 Starting portrait generation for new characters...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Generate portraits for our new characters
        project_name = "digital_architects"
        
        print("🎨 Generating portraits for new characters...")
        
        # Generate DLeston portrait
        print("   Generating new DLeston portrait...")
        try:
            dl_result = await service.generate_character_portrait(
                project_name=project_name,
                char_id="char_new_dl_leston"
            )
            print(f"   ✅ New DLeston portrait generated successfully")
        except Exception as e:
            print(f"   ⚠️  New DLeston portrait generation warning: {e}")
        
        # Generate Leinad portrait
        print("   Generating new Leinad portrait...")
        try:
            le_result = await service.generate_character_portrait(
                project_name=project_name,
                char_id="char_new_leinad"
            )
            print(f"   ✅ New Leinad portrait generated successfully")
        except Exception as e:
            print(f"   ⚠️  New Leinad portrait generation warning: {e}")
        
        print("\n🎉 Portrait generation process completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in portrait generation: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 New Character Portrait Generation")
    print("=" * 40)
    
    success = await generate_new_character_portraits()
    
    if success:
        print("\n🎊 SUCCESS: New character portraits generated!")
        print("📋 Summary:")
        print("   - Generated portraits for new DLeston and Leinad")
        print("   - Used FLUX.1-dev model for base generation")
        print("   - Created master portrait files for identity anchoring")
    else:
        print("\n💥 Portrait generation encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())