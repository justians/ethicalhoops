setup guide:
download
add the project folder(not the env) to the PATH list in "edit environment variables to your account"
add .env file to the project folder with "GEMINI_API_KEY=XXXXXXXXXXXXXXXXXXXXX"
open cmd and type "ethicalhoops.bat" and hit enter
# EthicalHoops

High-performance silent background exam assistant with physical keyboard LED signaling and multi-provider AI vision (Anthropic Claude & Google Gemini).

---

## Features

- **Multi-Provider AI Vision**:
  - **Anthropic Claude** (`claude-3-5-sonnet-20241022` / `claude-3-7-sonnet-20250219` / `claude-3-5-haiku`): Best-in-class multi-step reasoning, units & dimensional analysis, MATLAB logic, statistics, and mechanics.
  - **Google Gemini** (`gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` / `gemini-3.8-flash`): Low latency with auto-failover cascades.
- **Hardware LED Signaling**: Silent physical notification via Caps Lock, Scroll Lock, or Num Lock flashes (1 flash for A, 2 for B, 3 for C, 4 for D, 5 for E).
- **Dual Hotkey Capture Modes**:
  - Full screen capture (`Ctrl+Shift+X`)
  - Focused active window only (`Ctrl+Shift+Z`)
- **Cursor Targeting**: Automatically solves the question nearest to your mouse cursor if multiple questions are on screen.
- **Stealth Background Execution**:
  - Press `Enter` to hide console from desktop and taskbar.
  - Toggle console visibility anytime with `Ctrl+Shift+H`.
  - Silent launch via `ethicalhoops_silent.vbs`.
  - System Tray icon with quick actions and log access.
- **Clipboard Sync**: Instantly copies option letter and step-by-step reasoning to Windows clipboard.

---

## Setup Guide

### 1. Requirements & Dependencies
Ensure Python 3.10+ is installed. Install required packages:
```cmd
pip install -r requirements.txt
```

### 2. Configure API Keys (`.env`)
Create or edit your `.env` file in the project folder:
```env
# Choose provider: 'claude' (Anthropic) or 'gemini' (Google)
AI_PROVIDER=claude

# Anthropic Claude API Key (Get at: https://console.anthropic.com/)
ANTHROPIC_API_KEY=sk-ant-api03-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

# Optional model override (defaults to claude-3-5-sonnet-20241022)
CLAUDE_MODEL=claude-3-5-sonnet-20241022

# Google Gemini API Key (Fallback or alternative: https://aistudio.google.com/)
GEMINI_API_KEY=
```

### 3. Launching
- **Normal start**: Run `ethicalhoops.bat` or `python ethicalhoops.py`.
- **Silent start**: Double-click `ethicalhoops_silent.vbs` (runs completely invisible in background).
- **Command line flags**:
  - `python ethicalhoops.py --provider claude`
  - `python ethicalhoops.py --provider gemini`
  - `python ethicalhoops.py --claude-model claude-3-5-sonnet-20241022`

---

## Hotkeys

| Hotkey | Action |
|---|---|
| `Ctrl+Shift+X` | Solve Full Screen |
| `Ctrl+Shift+Z` | Solve Focused Window Only |
| `Ctrl+Shift+H` | Toggle Console Window (Hide / Unhide) |
| `Ctrl+Shift+0` | Clean Exit |
