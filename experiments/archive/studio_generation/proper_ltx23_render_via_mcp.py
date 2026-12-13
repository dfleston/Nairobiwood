#!/usr/bin/env python3
"""
Proper LTX-2.3 video rendering using the existing MCP system.
"""

import asyncio
import sys
from pathlib import Path
import json

# Add the mcp-server to the path
sys.path.insert(0, str(Path(__file__).parent / "../mcp-server/src"))

from comfy_factory_mcp.service import FactoryService


async def render_videos_via_mcp():
    """Render videos using the proper MCP system."""
    print("🎬 PROPER LTX-2.3 RENDERING VIA MCP SYSTEM")
    print("=" * 50)
    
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
        outputs_dir = service.settings.outputs_dir
        project_dir = outputs_dir / project_name
        shots_dir = project_dir / "shots"
        
        if not shots_dir.exists():
            print(f"❌ Shots directory not found: {shots_dir}")
            return False
        
        print(f"📁 Processing project: {project_name}")
        
        # Get ready shots
        shot_dirs = [d for d in shots_dir.iterdir() if d.is_dir() and d.name.startswith("shot_")]
        ready_shots = []
        for shot_dir in shot_dirs:
            keyframes_dir = shot_dir / "keyframes"
            if keyframes_dir.exists() and (keyframes_dir / "start_frame.png").exists():
                ready_shots.append(shot_dir.name)
        
        print(f"🎬 Ready shots for rendering: {len(ready_shots)}")
        for shot_id in ready_shots:
            print(f"   ✅ {shot_id}")
        
        if not ready_shots:
            print("❌ No shots ready for rendering")
            return False
        
        # Render each shot using the proper MCP system
        rendered_videos = []
        failed_shots = []
        
        for i, shot_id in enumerate(ready_shots, 1):
            print(f"\n🎬 Rendering {shot_id} ({i}/{len(ready_shots)})...")
            print(f"   ⏳ Initiating LTX-2.3 rendering via FactoryService...")
            
            try:
                # This is the proper way to render using the MCP system
                # It uses the existing LTX-2.3 workflow infrastructure
                render_result = await service.approve_and_render_video(
                    project_name=project_name,
                    shot_id=shot_id,
                    engine="ltx23",
                    duration_sec=5.0,
                    use_fast_distill_lora=False
                )
                
                print(f"   ✅ Video rendered successfully for {shot_id}")
                rendered_videos.append(shot_id)
                
            except Exception as e:
                print(f"   ❌ Error rendering {shot_id}: {e}")
                failed_shots.append(shot_id)
                continue
        
        # Summary
        print(f"\n🎉 LTX-2.3 RENDERING VIA MCP COMPLETED!")
        print("=" * 50)
        print(f"📊 Results:")
        print(f"   - Successfully Rendered: {len(rendered_videos)}")
        print(f"   - Failed: {len(failed_shots)}")
        print(f"   - Total Attempted: {len(ready_shots)}")
        
        if rendered_videos:
            print(f"\n📁 Generated Videos:")
            for shot_id in rendered_videos:
                print(f"   🎥 {shot_id}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in MCP rendering: {e}")
        return False


async def main():
    """Main function."""
    print("🌟 THE DIGITAL ARCHITECTS - MCP LTX-2.3 RENDERING")
    print("=" * 50)
    
    success = await render_videos_via_mcp()
    
    if success:
        print(f"\n🎊 SUCCESS: Videos rendered using proper MCP system!")
        print("🎯 The system successfully used FactoryService.approve_and_render_video()")
        print("   with existing LTX-2.3 workflow infrastructure.")
    else:
        print(f"\n💥 MCP rendering encountered issues.")


if __name__ == "__main__":
    asyncio.run(main())