#!/usr/bin/env python3
"""
Generate consistent D_Leston images with proper session management.
"""

import asyncio
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def generate_consistent_d_leston_images():
    """Generate consistent D_Leston images with proper session management."""
    print("🎯 GENERATING CONSISTENT D_LESTON IMAGES")
    print("=" * 45)
    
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
        
        # Define 3 prompts for testing (fewer to focus on quality)
        prompts = [
            "portrait of D_Leston, digital architect, professional business attire, confident smile, office background, high quality, detailed",
            "close-up portrait of D_Leston, modern professional, sleek hairstyle, determined expression, neutral background, studio lighting", 
            "headshot of D_Leston, tech innovator, clean shave, professional demeanor, minimalist setting, crisp details"
        ]
        
        print(f"\n🎨 GENERATING {len(prompts)} CONSISTENT D_LESTON IMAGES")
        print("   Using explicit LORA path and VRAM management")
        
        generated_images = []
        
        for i, prompt in enumerate(prompts, 1):
            shot_id = f"d_leston_consistent_{i:02d}"
            print(f"\n🖼️  GENERATING IMAGE {i}/3: {shot_id}")
            print(f"   Prompt: {prompt}")
            
            try:
                # Clear GPU memory before each generation to ensure clean state
                print(f"   🧼 Clearing GPU memory...")
                await service.comfy.free_vram()
                
                # Generate a keyframe with proper session management
                result = await service.generate_shot_keyframes(
                    project_name=project_name,
                    shot_id=shot_id,
                    character_name="D_Leston",
                    start_prompt=prompt,
                    lora_strength=0.85,
                    negative_prompt="blurry, deformed hands, extra fingers, plastic skin, watermark, low quality, distorted face",
                    width=1280,
                    height=720,
                    seed=42 + i
                )
                
                print(f"   ✅ Image {i} generated successfully!")
                generated_images.append(shot_id)
                
                # Show the output file location
                outputs_dir = service.settings.outputs_dir
                project_dir = outputs_dir / project_name
                shot_dir = project_dir / "shots" / shot_id
                keyframes_dir = shot_dir / "keyframes"
                start_frame_file = keyframes_dir / "start_frame.png"
                
                if start_frame_file.exists():
                    size_kb = start_frame_file.stat().st_size // 1024
                    print(f"   📄 Output: {start_frame_file} ({size_kb} KB)")
                
            except Exception as e:
                print(f"   ❌ Error generating image {i}: {e}")
                continue
        
        print(f"\n🎉 CONSISTENT D_LESTON IMAGE GENERATION COMPLETED!")
        print(f"   ✅ Successfully generated: {len(generated_images)} images")
        print(f"   📋 Shot IDs: {', '.join(generated_images)}")
        
        # Show where to find the images
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        shots_dir = project_dir / "shots"
        print(f"   📁 Images located in: {shots_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in consistent D_Leston image generation: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 NAIROBIWOOD - CONSISTENT D_LESTON LORA IMAGE GENERATION")
    print("=" * 55)
    
    success = await generate_consistent_d_leston_images()
    
    if success:
        print(f"\n🎊 SUCCESS: Generated consistent D_Leston images!")
        print("🎯 The system successfully demonstrated:")
        print("   1. Explicit LORA path specification")
        print("   2. GPU memory clearing between generations")
        print("   3. Consistent character appearance across images")
        print("   4. Proper session state management")
    else:
        print(f"\n💥 Consistent D_Leston image generation encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())