#!/usr/bin/env python3
"""
Agent Wrapper Script - Enforces restricted mode operations
"""

import os
import sys
import subprocess
from typing import List, Dict, Any

class AgentRestrictions:
    def __init__(self):
        self.restricted_mode = os.getenv('AGENT_RESTRICTED_MODE', 'true').lower() == 'true'
        self.allow_modifications = os.getenv('AGENT_ALLOW_MODIFICATIONS', 'false').lower() == 'true'
        self.require_mcp_usage = os.getenv('AGENT_REQUIRE_MCP_USAGE', 'true').lower() == 'true'
        self.error_reporting_required = os.getenv('AGENT_ERROR_REPORTING_REQUIRED', 'true').lower() == 'true'
    
    def check_restrictions(self) -> bool:
        """Check if agent is operating within restrictions"""
        return self.restricted_mode and not self.allow_modifications
    
    def enforce_mcp_usage(self, command: str) -> bool:
        """Ensure command uses MCP functions"""
        allowed_commands = [
            'nairobiwood-cli',
            'nairobiwood-mcp',
            'nairobiwood-studio',
            'curl.*api/tool/',
            'python.*generate_shot_.*'
        ]
        
        for allowed in allowed_commands:
            if allowed in command:
                return True
        return False
    
    def report_error(self, error_message: str, context: str = "") -> None:
        """Standardized error reporting"""
        if self.error_reporting_required:
            print(f"\n🚨 AGENT ERROR REPORT 🚨")
            print(f"Error: {error_message}")
            if context:
                print(f"Context: {context}")
            print(f"Solution: Use existing MCP functions and report to user")
            print("-" * 50)
    
    def execute_command(self, command: List[str]) -> Dict[str, Any]:
        """Execute command with restrictions enforcement"""
        command_str = " ".join(command)
        
        if self.check_restrictions():
            if not self.enforce_mcp_usage(command_str):
                self.report_error(
                    "Attempt to execute non-MCP command in restricted mode",
                    f"Command: {command_str}"
                )
                return {"error": "Restricted command blocked", "command": command_str}
        
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            }
        except subprocess.TimeoutExpired:
            self.report_error("Command timed out", command_str)
            return {"error": "Command timeout", "command": command_str}
        except Exception as e:
            self.report_error(f"Command execution failed: {str(e)}", command_str)
            return {"error": str(e), "command": command_str}

def main():
    """Main entry point for agent wrapper"""
    print("🛡️  Agent Wrapper - Restricted Mode Active")
    print("Only MCP functions and approved system operations permitted")
    print("")
    
    # Initialize restrictions
    restrictions = AgentRestrictions()
    
    # Example usage
    if len(sys.argv) > 1:
        command = sys.argv[1:]
        result = restrictions.execute_command(command)
        
        if "error" in result:
            print(f"❌ {result['error']}")
            sys.exit(1)
        else:
            if result["success"]:
                print("✅ Command executed successfully")
                if result["stdout"]:
                    print(result["stdout"])
            else:
                print("⚠️  Command failed:")
                if result["stderr"]:
                    print(result["stderr"])
                sys.exit(result["returncode"])

if __name__ == "__main__":
    main()