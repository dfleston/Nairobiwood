# Nairobiwood MCP System - VS Code Integration

This document explains how to use the Nairobiwood MCP system within VS Code.

## Agent Operating Restrictions

⚠️ **AGENT RESTRICTIONS ACTIVE** ⚠️
Agents operating in this environment are subject to strict restrictions:
- Code modification prohibited
- Script creation forbidden  
- Parallel execution blocked
- Must use existing architecture only

See `AGENT_INSTRUCTIONS.md` for full details.

## Quick Start

1. Open this workspace in VS Code
2. Use `Cmd+Shift+P` and type "Tasks: Run Task" to access all Nairobiwood commands
3. Or use `Cmd+Shift+B` for build tasks

## Available Tasks

### Main Operations
- **Activate Nairobiwood Environment** - Sets up the environment variables
- **Start MCP Server** - Starts the main MCP server (provides tools and skills)
- **Start Director Studio** - Starts the web interface on http://127.0.0.1:8190
- **Build Frontend** - Builds the Director Studio frontend application

### Utility Commands
- **Nairobiwood CLI Status** - Check current factory status
- **Nairobiwood CLI Help** - Show available CLI commands

## Debug Configurations

### Python Debugging
- **Nairobiwood MCP Server** - Debug the main server code
- **Nairobiwood CLI** - Debug CLI commands
- **Nairobiwood Studio Server** - Debug the web studio server

## Command Line Usage

Once activated, you can use these commands directly in the terminal:

```bash
# Core services
nairobiwood-mcp          # Start the MCP server
nairobiwood-studio       # Start the Director Studio web server
nairobiwood-cli          # Command-line interface

# Common CLI commands
nairobiwood-cli status   # Check factory status
nairobiwood-cli --help   # Show all CLI options
```

## Web Interface

The Director Studio is available at: http://127.0.0.1:8190

## Environment Variables

The system uses these key environment variables:
- `NAIROBIWOOD_HOME` - Root of the Nairobiwood installation
- Python virtual environment at `./venv`

All tools are accessible through the PATH when the environment is activated.