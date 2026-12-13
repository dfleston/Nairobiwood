#!/usr/bin/env python3
"""
Process the full digital_architects story and generate keyframes.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def generate_story_keyframes():
    """Generate keyframes for the digital architects story."""
    print("🎬 Starting story keyframe generation...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        project_name = "digital_architects"
        
        # Generate scene keyframes using the reference story structure
        print("\n🎬 Generating keyframes for The Digital Architects...")
        
        # Generate all scenes at once using generate_scene_keyframes
        result = await service.generate_scene_keyframes(
            project_name=project_name
        )
        
        print(f"✅ Scene keyframes generated successfully")
        print(f"   - Generated {result.get('count', 0)} shots")
        print(f"   - Shot IDs: {result.get('shot_ids', [])}")
        
        print("\n🎉 Story keyframe generation completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in story keyframe generation: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 Digital Architects Story Keyframe Generation")
    print("=" * 50)
    
    success = await generate_story_keyframes()
    
    if success:
        print("\n🎊 SUCCESS: Story keyframes generated!")
        print("📋 Summary:")
        print("   - Processed The Digital Architects story")
        print("   - Generated keyframes for all scenes and shots")
        print("   - Used Leinad and Dleston master character portraits")
    else:
        print("\n💥 Story keyframe generation encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())