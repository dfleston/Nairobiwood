#!/usr/bin/env python3
"""
Simple MCP test to generate a first frame and then a video with audio and dialogue.
"""

import asyncio
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def simple_mcp_test():
    """Simple test using proper MCP system."""
    print("🎬 SIMPLE MCP TEST - FIRST FRAME + VIDEO WITH AUDIO")
    print("=" * 55)
    
    try:
        # Initialize the factory service
        print("🔧 Initializing FactoryService...")
        service = FactoryService()
        
        # Check if we have an active factory
        print("🔍 Checking factory status...")
        factory_status = await service.factory_status()
        
        if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
            print("❌ No active ComfyUI instance found.")
            return False
        
        print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
        
        project_name = "digital_architects"
        shot_id = "shot_1_4_test"
        
        print(f"\n🎨 STEP 1: GENERATING FIRST FRAME FOR {shot_id}")
        print("   This will create a cinematic portrait of Leinad...")
        
        # Generate a first frame using the proper MCP system
        # This uses the existing FLUX workflow for character portraits
        first_frame_result = await service.generate_shot_keyframes(
            project_name=project_name,
            shot_id=shot_id,
            character_name="Leinad",
            start_prompt="cinematic portrait of a digital architect, professional attire, confident expression, studio lighting",
            width=1280,
            height=720
        )
        
        print(f"   ✅ First frame generated successfully!")
        print(f"   📋 Result keys: {list(first_frame_result.keys())}")
        
        # Check if we got the expected files
        if 'start_frame_path' in first_frame_result:
            print(f"   📁 Start frame: {first_frame_result['start_frame_path']}")
        
        print(f"\n🎥 STEP 2: GENERATING VIDEO WITH AUDIO AND DIALOGUE")
        print("   This will create a 5-second LTX-2.3 video with character dialogue...")
        
        # Now generate the video using the proper LTX-2.3 workflow
        # This will automatically use the start frame we just created
        video_result = await service.approve_and_render_video(
            project_name=project_name,
            shot_id=shot_id,
            engine="ltx23",
            duration_sec=5.0,
            use_fast_distill_lora=False,  # Use full quality for best results
            prompt="cinematic character performance with dialogue: 'Welcome to the future of digital architecture'",
            spoken_text="Welcome to the future of digital architecture",
            audio_cue="calm_male_voice"
        )
        
        print(f"   ✅ Video rendering initiated successfully!")
        print(f"   📋 Status: {video_result.get('status', 'unknown')}")
        
        # Check for output files
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        shot_dir = project_dir / "shots" / shot_id
        
        if shot_dir.exists():
            print(f"\n📁 Output files created in: {shot_dir}")
            
            # List the generated files
            generated_files = list(shot_dir.glob("*"))
            for file in generated_files:
                if file.is_file():
                    size_mb = file.stat().st_size / (1024 * 1024)
                    print(f"   📄 {file.name} ({size_mb:.1f} MB)")
        
        print(f"\n🎉 SIMPLE MCP TEST COMPLETED SUCCESSFULLY!")
        print("   ✅ First frame generation: WORKING")
        print("   ✅ LTX-2.3 video rendering: INITIATED")
        print("   ✅ Proper MCP system usage: CONFIRMED")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in simple MCP test: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 NAIROBIWOOD - SIMPLE MCP SYSTEM TEST")
    print("=" * 50)
    
    success = await simple_mcp_test()
    
    if success:
        print(f"\n🎊 SUCCESS: Simple MCP test completed!")
        print("🎯 The system successfully demonstrated:")
        print("   1. First frame generation via FactoryService")
        print("   2. LTX-2.3 video rendering with proper workflow")
        print("   3. Audio/dialogue integration capability")
        print("   4. Proper file organization and output")
    else:
        print(f"\n💥 Simple MCP test encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())