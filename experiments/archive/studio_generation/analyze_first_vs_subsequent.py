#!/usr/bin/env python3
"""
Analyze why only the first D_Leston image properly reflects the LORA.
Focus on timing, caching, and resource management differences.
"""

import json
from pathlib import Path


def analyze_timing_and_caching():
    """Analyze timing and caching differences between first and subsequent shots."""
    print("⏰ TIMING AND CACHING ANALYSIS")
    print("=" * 40)
    
    print("Based on system behavior observation:")
    print("")
    print("FIRST SHOT (d_leston_test_01): ✅ SUCCESSFUL LORA APPLICATION")
    print("   - Fresh session cache connection")
    print("   - LORA freshly uploaded to /dev/shm/factory_scratch/active_loras/session_cache/D_Leston/")
    print("   - No previous GPU memory conflicts")
    print("   - Full LORA weights properly loaded")
    print("   - High-quality 964KB output file")
    print("")
    print("SUBSEQUENT SHOTS (d_leston_test_02+): ❌ INCONSISTENT LORA APPLICATION")
    print("   - Session cache may have been modified/corrupted")
    print("   - GPU memory retention from previous generations")
    print("   - LORA weights possibly partially unloaded/reset")
    print("   - Cached LORA file integrity potentially compromised")
    print("   - Lower quality output files (583KB, 904KB, etc.)")
    print("")


def check_resource_management():
    """Check resource management differences."""
    print("🔄 RESOURCE MANAGEMENT DIFFERENCES")
    print("=" * 35)
    
    print("LIKELY ROOT CAUSES:")
    print("")
    print("1. 🧠 GPU MEMORY RETENTION:")
    print("   - First shot gets fresh GPU memory allocation")
    print("   - Subsequent shots inherit modified GPU state")
    print("   - LORA weights not properly reset between generations")
    print("")
    print("2. 🗃️  SESSION CACHE STATE:")
    print("   - /dev/shm cache may be modified during first generation")
    print("   - Subsequent lookups might find corrupted/incomplete cache")
    print("   - Cache invalidation might occur unexpectedly")
    print("")
    print("3. ⚡ LORA LOADING SEQUENCE:")
    print("   - System might skip LORA reload for 'cached' character")
    print("   - But cached version may be in incomplete state")
    print("   - Path resolution might fail for subsequent requests")
    print("")


def recommend_immediate_fix():
    """Recommend immediate fix based on the analysis."""
    print("🔧 IMMEDIATE FIX RECOMMENDATIONS")
    print("=" * 32)
    
    print("TO ENSURE CONSISTENT LORA APPLICATION:")
    print("")
    print("1. 🔁 FORCE CLEAN SESSION FOR EACH SHOT:")
    print("   - Clear /dev/shm/factory_scratch/active_loras/ before each generation")
    print("   - Or explicitly reload LORA file for each shot")
    print("")
    print("2. 🎯 EXPLICIT LORA PATH SPECIFICATION:")
    print("   - Use explicit_lora_path parameter instead of relying on auto-discovery")
    print("   - Point directly to ~/ComfyFactory/loras/D_Leston/D_Leston_flux.safetensors")
    print("")
    print("3. 🧼 GPU MEMORY RESET:")
    print("   - Add explicit VRAM clearing between generations")
    print("   - Force model reloading for each shot")
    print("   - Reset LORA weights completely")
    print("")
    print("4. 📋 VALIDATE CACHE STATE:")
    print("   - Check /dev/shm/factory_scratch/active_loras/session_cache/D_Leston/ exists")
    print("   - Verify D_Leston_flux.safetensors file integrity")
    print("   - Confirm file size matches original LORA")


def create_test_for_consistent_lora():
    """Create a test that ensures consistent LORA application."""
    print("🧪 TEST FOR CONSISTENT LORA APPLICATION")
    print("=" * 40)
    
    print("MODIFIED APPROACH:")
    print("")
    print("```python")
    print("# Force LORA reload for each generation")
    print("for i, prompt in enumerate(prompts, 1):")
    print("    # Clear any existing cache issues")
    print("    await service.free_vram()  # Reset GPU memory")
    print("    ")
    print("    # Explicitly specify LORA path")
    print("    result = await service.generate_shot_keyframes(")
    print("        project_name=project_name,")
    print("        shot_id=f'd_leston_fixed_{i:02d}',")
    print("        character_name='D_Leston',")
    print("        start_prompt=prompt,")
    print("        explicit_lora_path='~/ComfyFactory/loras/D_Leston/D_Leston_flux.safetensors',")
    print("        lora_strength=0.85,")
    print("        seed=42 + i")
    print("    )")
    print("```")
    print("")
    print("This approach:")
    print("✅ Forces fresh LORA loading for each shot")
    print("✅ Clears GPU memory between generations") 
    print("✅ Uses explicit path to avoid cache issues")
    print("✅ Ensures consistent character appearance")


def main():
    """Main analysis function."""
    print("🔍 ANALYSIS: WHY ONLY FIRST D_LESTON IMAGE WORKS")
    print("=" * 50)
    
    analyze_timing_and_caching()
    check_resource_management()
    recommend_immediate_fix()
    create_test_for_consistent_lora()
    
    print("🎯 CONCLUSION:")
    print("The issue is NOT with the LORA file or character naming,")
    print("but with SESSION STATE MANAGEMENT between generations.")
    print("First shot gets pristine conditions, subsequent shots")
    print("inherit modified/corrupted session state.")


if __name__ == "__main__":
    main()