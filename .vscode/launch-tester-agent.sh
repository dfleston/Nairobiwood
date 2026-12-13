#!/bin/bash
# Launch Script for Nairobiwood Tester Agent

echo "🚀 Launching Nairobiwood Tester Agent"
echo "======================================"
echo ""
echo "👤 Agent Persona: Restricted System Tester"
echo "📋 Role: Validate Nairobiwood workflows without system modifications"
echo "🔒 Mode: Read-only with MCP function access only"
echo ""

# Source environment
source ./activate-nairobiwood.sh 2>/dev/null || echo "Note: Environment activation script not found"

# Set agent restrictions
export AGENT_RESTRICTED_MODE=true
export AGENT_ALLOW_MODIFICATIONS=false
export AGENT_REQUIRE_MCP_USAGE=true
export AGENT_ERROR_REPORTING_REQUIRED=true
export AGENT_PERSONA="tester"

echo "🔧 Loading tester agent configuration..."
echo "📄 Config: .vscode/agent-personas/tester.json"
echo ""

# Display agent capabilities
echo "⚡ Tester Agent Capabilities:"
echo "   • Execute Nairobiwood MCP functions"
echo "   • Run CLI tools (nairobiwood-cli, etc.)"
echo "   • Access web API endpoints"
echo "   • Read system files and outputs"
echo "   • Report errors with context"
echo ""

echo "🚫 Tester Agent Restrictions:"
echo "   ✗ Cannot modify source code"
echo "   ✗ Cannot create new scripts"
echo "   ✗ Cannot run parallel processes"
echo "   ✗ Must use existing architecture"
echo "   ✗ Requires approval for actions"
echo ""

echo "📋 Testing Workflow:"
echo "   1. System status validation"
echo "   2. FLUX keyframe generation with D_Leston LoRA"
echo "   3. LTX video rendering (no LoRA)"
echo "   4. Output verification"
echo ""

echo "🔄 Ready for testing commands!"
echo "💡 Use 'nairobiwood-cli status' to check system"
echo "💡 Use MCP functions for generation tasks"
echo ""
echo "Press Ctrl+C to exit tester agent mode"
echo ""

# Keep the session alive
while true; do
    sleep 1
done