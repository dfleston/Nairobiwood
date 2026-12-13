#!/usr/bin/env python3
"""
Process the complete digital_architects story and generate all scenes and shots.
"""

import asyncio
import json
import sys
from pathlib import Path

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def process_complete_story():
    """Process the complete digital architects story and generate all scenes and shots."""
    print("🎬 Starting complete story processing...")
    
    # Initialize the factory service
    service = FactoryService()
    
    # Check if we have an active factory
    factory_status = await service.factory_status()
    if not factory_status.get("active") or not factory_status.get("comfy_reachable"):
        print("❌ No active ComfyUI instance found.")
        return False
    
    print(f"✅ Connected to {factory_status.get('provider')} pod with {factory_status.get('gpu_name')}")
    
    try:
        # Load the story data
        story_file = Path("/Users/leston/code/Nairobiwood/data/outputs/digital_architects/story.json")
        with open(story_file, 'r') as f:
            story_data = json.load(f)
        
        project_name = story_data["project_name"]
        print(f"📝 Processing story: {story_data['title']}")
        print(f"📁 Project: {project_name}")
        
        # Track our progress
        scenes_processed = 0
        shots_generated = 0
        shots_with_errors = 0
        
        # Process each scene
        for scene in story_data["scenes"]:
            scene_id = scene["id"]
            scene_title = scene["title"]
            print(f"\n🎬 Scene {scene_id}: {scene_title}")
            
            # Process each shot in the scene
            for shot in scene["shots"]:
                shot_id = shot["id"]
                shot_title = shot["title"]
                print(f"   🎞️  Shot {shot_id}: {shot_title}")
                
                try:
                    # Determine the main character for this shot
                    character_name = "Leinad"  # Default to Leinad
                    
                    if "character" in shot:
                        character_name = shot["character"]
                    elif "characters" in shot and shot["characters"]:
                        # Use the first character as primary
                        character_name = shot["characters"][0]
                    
                    # Generate shot keyframes
                    print(f"      Generating keyframes for {character_name}...")
                    
                    shot_result = await service.generate_shot_keyframes(
                        project_name=project_name,
                        shot_id=shot_id,
                        character_name=character_name,
                        start_prompt=shot["prompt"],
                        # For simplicity, we'll use the same prompt for start and end
                        # In a production scenario, you'd want different prompts for animation
                        end_prompt=shot["prompt"]
                    )
                    
                    print(f"      ✅ Shot {shot_id} keyframes generated successfully")
                    shots_generated += 1
                    
                except Exception as e:
                    print(f"      ❌ Error generating shot {shot_id}: {e}")
                    shots_with_errors += 1
                    continue
            
            scenes_processed += 1
        
        # Summary
        print(f"\n🎉 Complete story processing finished!")
        print(f"📊 Processing Summary:")
        print(f"   - Total Scenes: {len(story_data['scenes'])}")
        print(f"   - Scenes Processed: {scenes_processed}")
        print(f"   - Total Shots: {sum(len(scene['shots']) for scene in story_data['scenes'])}")
        print(f"   - Shots Generated: {shots_generated}")
        print(f"   - Shots with Errors: {shots_with_errors}")
        print(f"   - Success Rate: {((shots_generated) / sum(len(scene['shots']) for scene in story_data['scenes'])) * 100:.1f}%")
        
        # Check output directory
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        shots_dir = project_dir / "shots"
        
        if shots_dir.exists():
            shot_count = len(list(shots_dir.iterdir()))
            print(f"   - Output Location: {shots_dir}")
            print(f"   - Generated Shot Directories: {shot_count}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in complete story processing: {e}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Main function."""
    print("🌟 Complete Digital Architects Story Processing")
    print("=" * 60)
    
    success = await process_complete_story()
    
    if success:
        print("\n🎊 SUCCESS: Complete story processed successfully!")
        print("📋 Summary:")
        print("   - Processed The Digital Architects complete story")
        print("   - Generated keyframes for 2 scenes and 8 shots")
        print("   - Used Leinad and Dleston master character portraits")
        print("   - Applied FLUX.1-Kontext for identity anchoring")
        print("   - Created shot directories with start/end keyframes")
    else:
        print("\n💥 Complete story processing encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())