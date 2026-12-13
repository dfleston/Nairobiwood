# Agent Operating Instructions

## RESTRICTED MODE ACTIVE
Agents operating in this environment are subject to strict restrictions:

### ⚠️ CODE MODIFICATION PROHIBITED
- **DO NOT** modify existing source code files
- **DO NOT** create new script files outside of designated directories
- **DO NOT** make parallel modifications to multiple files

### ✅ APPROVED ACTIONS ONLY
1. **Use Existing MCP Functions**: All operations must use established system APIs
2. **Report Errors**: Any issues must be reported through proper channels
3. **Follow Architecture**: Adhere to documented workflows and procedures

### 🚫 PROHIBITED ACTIONS
- Creating standalone scripts (`.sh`, `.py`, `.js` files outside workflow)
- Modifying core system files
- Parallel execution of multiple processes
- Direct file system manipulation
- Bypassing error reporting requirements

### 📋 REQUIRED ERROR REPORTING
When encountering issues:
1. **Document the error** with full context
2. **Identify the root cause** from system perspective
3. **Provide solution approach** using existing tools
4. **Request user approval** before any modifications

### 🔧 ARCHITECTURE COMPLIANCE
All actions must follow the established Nairobiwood workflow:
1. Use `nairobiwood-cli` for system operations
2. Use MCP functions for generation tasks
3. Follow proper initialization sequences
4. Respect cloud resource limitations
5. Use existing models and configurations

### 👤 AGENT PERSONA: TESTER
This environment uses the "Tester" agent persona:
- **Profile**: `.vscode/agent-personas/tester.json`
- **Launcher**: `launch-tester-agent.sh`
- **Documentation**: `AGENT_TESTER_PERSONA.md`
- **Restrictions**: Read-only with MCP access only

### 📞 COMMUNICATION PROTOCOL
- Report status updates regularly
- Request clarification when uncertain
- Explain reasoning behind all recommendations
- Wait for explicit user approval before proceeding with restricted actions

## SYSTEM STATE MONITORING
Environment variables indicate current restrictions:
- `AGENT_RESTRICTED_MODE=true`
- `AGENT_ALLOW_MODIFICATIONS=false`
- `AGENT_REQUIRE_MCP_USAGE=true`

Any violation of these restrictions will result in immediate termination of agent operations.