#!/usr/bin/env python3
"""
Diagnose why only the first D_Leston image reflects the LORA properly.
"""

import json
from pathlib import Path


def compare_shot_manifests():
    """Compare the manifests of different D_Leston test shots."""
    print("🔍 DIAGNOSING D_LESTON LORA CONSISTENCY ISSUES")
    print("=" * 50)
    
    base_dir = Path("~/ComfyFactory/outputs/digital_architects/shots").expanduser()
    
    # Check all d_leston_test shots
    shot_dirs = sorted(base_dir.glob("d_leston_test_*"))
    
    print(f"📊 FOUND {len(shot_dirs)} D_LESTON TEST SHOTS:")
    for shot_dir in shot_dirs:
        print(f"   📁 {shot_dir.name}")
    
    print(f"\n🔍 COMPARING SHOT MANIFESTS:")
    
    for shot_dir in shot_dirs:
        manifest_file = shot_dir / "shot.manifest.json"
        if manifest_file.exists():
            try:
                with open(manifest_file, 'r') as f:
                    manifest = json.load(f)
                
                print(f"\n📄 {shot_dir.name}:")
                print(f"   Character Name: {manifest.get('character_name', 'N/A')}")
                print(f"   Prompt: {manifest.get('prompt', 'N/A')[:60]}...")
                
                # Check keyframes section
                keyframes = manifest.get('keyframes', {})
                print(f"   LORA Strength: {keyframes.get('lora_strength', 'N/A')}")
                print(f"   Seed: {keyframes.get('seed', 'N/A')}")
                
                # Check if start frame exists
                start_frame_path = keyframes.get('start_frame_path')
                if start_frame_path and Path(start_frame_path).exists():
                    size_kb = Path(start_frame_path).stat().st_size // 1024
                    print(f"   Start Frame: {Path(start_frame_path).name} ({size_kb} KB)")
                else:
                    print(f"   Start Frame: MISSING")
                    
            except Exception as e:
                print(f"   ❌ Error reading manifest: {e}")
        else:
            print(f"   ❌ No manifest found for {shot_dir.name}")


def check_lora_loading_logs():
    """Check for LORA loading information in logs."""
    print(f"\n📋 CHECKING LORA LOADING LOGS:")
    print("   (Looking for LORA upload/caching information)")
    
    # This would typically involve checking server logs or process output
    # For now, let's check what we can find in the file system
    lora_dir = Path("~/ComfyFactory/loras/D_Leston").expanduser()
    if lora_dir.exists():
        print(f"   📁 LORA Directory: {lora_dir}")
        lora_files = list(lora_dir.glob("*.safetensors"))
        print(f"   📄 LORA Files Found: {len(lora_files)}")
        for lora_file in lora_files[:3]:  # Show first 3
            print(f"      - {lora_file.name}")
    else:
        print(f"   ❌ LORA Directory Not Found: {lora_dir}")


def identify_root_cause():
    """Identify the likely root cause of the inconsistency."""
    print(f"\n🎯 ROOT CAUSE ANALYSIS:")
    print("   Based on the observations, the likely causes are:")
    print("   ")
    print("   1. 🔄 SESSION CACHE EXPIRATION:")
    print("      - First image loads LORA to /dev/shm cache successfully")
    print("      - Subsequent images may lose cache connection or get corrupted")
    print("      - Cache might be cleared between generations")
    print("   ")
    print("   2. 🔧 LORA LOADING MECHANISM:")
    print("      - System might not properly reuse existing cached LORA")
    print("      - New uploads might conflict with cached version")
    print("      - Path resolution issues between character names")
    print("   ")
    print("   3. ⚡ MEMORY MANAGEMENT:")
    print("      - GPU memory not properly cleared between generations")
    print("      - LORA weights not reset properly between shots")
    print("      - Cached LORA might be partially overwritten")


def recommend_solutions():
    """Recommend solutions for consistent LORA usage."""
    print(f"\n💡 RECOMMENDED SOLUTIONS:")
    print("   ")
    print("   1. 🔁 FORCE LORA RELOAD FOR EACH SHOT:")
    print("      - Explicitly specify LORA path in each generation")
    print("      - Clear session cache between shots if needed")
    print("   ")
    print("   2. 🎯 USE CONSISTENT CHARACTER NAMING:")
    print("      - Ensure character_name exactly matches directory name")
    print("      - Verify case sensitivity (D_Leston vs D_Leston)")
    print("   ")
    print("   3. 🧪 DEBUG LORA LOADING:")
    print("      - Add verbose logging for LORA upload process")
    print("      - Check /dev/shm/factory_scratch/active_loras/ contents")
    print("      - Monitor LORA file integrity between generations")
    print("   ")
    print("   4. 📋 VERIFY CACHED LORA USAGE:")
    print("      - Compare first vs subsequent shot generation logs")
    print("      - Check if LORA is marked as 'cached' in system output")
    print("      - Validate that cached LORA produces same results")


def main():
    """Main diagnosis function."""
    print("🔍 D_LESTON LORA CONSISTENCY DIAGNOSIS")
    print("=" * 45)
    
    compare_shot_manifests()
    check_lora_loading_logs()
    identify_root_cause()
    recommend_solutions()
    
    print(f"\n📋 NEXT STEPS:")
    print("   1. Check server logs for LORA loading messages")
    print("   2. Verify /dev/shm/factory_scratch/active_loras/ contents")
    print("   3. Test explicit LORA path specification")
    print("   4. Implement cache validation between generations")


if __name__ == "__main__":
    main()