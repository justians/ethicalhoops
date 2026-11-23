"""
ethicalhoops.py - High-performance silent background exam assistant with physical LED signaling.

Workflow:
1. Listens for global hotkeys:
   - Full Screen Solve:  Ctrl+Shift+X
   - Active Window Solve: Ctrl+Shift+Z
   - Toggle Debug Window: Ctrl+Shift+H
   - Clean Exit:         Ctrl+Shift+0
2. Captures full primary screen or active focused window directly into memory.
3. Automatically targets the question closest to the active mouse cursor.
4. Compresses screenshot to JPEG in-memory and sends to Gemini with structured output (CoT reasoning + answer index).
5. Signals the winning answer choice (1-5) via physical keyboard LED flashes (Caps Lock, Scroll Lock, or Num Lock).
6. Optionally copies the answer letter and reasoning to the Windows clipboard.
7. Supports instant hiding from taskbar/dock and an optional background system tray icon.
"""

import argparse
import base64
import ctypes
import ctypes.wintypes
import io
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple, Union

from dotenv import load_dotenv

# Load environment variables early so configuration can read them
load_dotenv()

from google import genai
from google.genai import types
import mss
from PIL import Image, ImageDraw, ImageGrab
from pydantic import BaseModel, Field
from pynput import keyboard

# Optional Anthropic Claude integration
try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

# Optional integrations
try:
    import pyperclip
    HAS_PYPERCLIP = True
except ImportError:
    HAS_PYPERCLIP = False

try:
    import pystray
    HAS_PYSTRAY = True
except ImportError:
    HAS_PYSTRAY = False


# ==============================================================================
# Configuration
# ==============================================================================
TRIGGER_HOTKEY = os.getenv("TRIGGER_HOTKEY", "<ctrl>+<shift>+x")
TRIGGER_WINDOW_HOTKEY = os.getenv("TRIGGER_WINDOW_HOTKEY", "<ctrl>+<shift>+z")
EXIT_HOTKEY = os.getenv("EXIT_HOTKEY", "<ctrl>+<shift>+0")
HIDE_HOTKEY = os.getenv("HIDE_HOTKEY", "<ctrl>+<shift>+h")

# AI Provider Configuration: 'auto', 'claude', or 'gemini'
AI_PROVIDER = os.getenv("AI_PROVIDER", "auto").lower()

# Claude Model Configuration (Anthropic)
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
CLAUDE_MODELS_TO_TRY = list(
    dict.fromkeys([
        CLAUDE_MODEL,
        "claude-sonnet-4-6",
        "claude-sonnet-5",
        "claude-haiku-4-5-20251001",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-3-5-sonnet-latest",
        "claude-3-5-sonnet-20241022",
    ])
)

# Gemini Model Configuration (Google)
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODEL = MODEL_NAME

# Candidate models to try in order if Google experiences 503 capacity spikes
MODELS_TO_TRY = list(
    dict.fromkeys([
        MODEL_NAME,
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.8-flash",
    ])
)
GEMINI_MODELS_TO_TRY = MODELS_TO_TRY

# Flash Speed Mode: 'fast' or 'normal'
FLASH_SPEED_MODE = os.getenv("FLASH_SPEED", "fast").lower()
if FLASH_SPEED_MODE == "normal":
    FLASH_ON_DURATION = float(os.getenv("FLASH_ON_DURATION", "0.25"))
    FLASH_OFF_DURATION = float(os.getenv("FLASH_OFF_DURATION", "0.35"))
    FLUTTER_DURATION = float(os.getenv("FLUTTER_DURATION", "0.08"))
else:
    # 'fast' mode: snappy ~1.3s total signaling time for option 5
    FLASH_ON_DURATION = float(os.getenv("FLASH_ON_DURATION", "0.12"))
    FLASH_OFF_DURATION = float(os.getenv("FLASH_OFF_DURATION", "0.15"))
    FLUTTER_DURATION = float(os.getenv("FLUTTER_DURATION", "0.06"))

# Signaling Key: 'CAPS_LOCK', 'SCROLL_LOCK', or 'NUM_LOCK'
SIGNAL_KEY_NAME = os.getenv("SIGNAL_KEY", "CAPS_LOCK").upper()

# Feature toggles
ENABLE_CLIPBOARD = os.getenv("ENABLE_CLIPBOARD", "true").lower() in ("true", "1", "yes")
ENABLE_TRAY = os.getenv("ENABLE_TRAY", "true").lower() in ("true", "1", "yes")

# Windows Virtual-Key & Scan codes
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

SIGNAL_KEY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "CAPS_LOCK": {
        "vk": 0x14,
        "scan": 0x45,
        "extended": False,
        "name": "Caps Lock",
        "pynput_key": keyboard.Key.caps_lock,
    },
    "SCROLL_LOCK": {
        "vk": 0x91,
        "scan": 0x46,
        "extended": False,
        "name": "Scroll Lock",
        "pynput_key": keyboard.Key.scroll_lock,
    },
    "NUM_LOCK": {
        "vk": 0x90,
        "scan": 0x45,
        "extended": True,
        "name": "Num Lock",
        "pynput_key": keyboard.Key.num_lock,
    },
}

ACTIVE_SIGNAL_KEY = SIGNAL_KEY_CONFIGS.get(SIGNAL_KEY_NAME, SIGNAL_KEY_CONFIGS["CAPS_LOCK"])

# Backwards compatibility constants
VK_CAPITAL = 0x14
SCAN_CAPITAL = 0x45

# Windows Console Window Control
SW_HIDE = 0
SW_SHOW = 5

# Fallback keyboard controller
_kb_controller = keyboard.Controller()

# Concurrency lock
processing_lock = threading.Lock()

# Logging setup with rotating file handler (max 2MB, 2 backups)
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ethicalhoops.log")
_log_handlers = [
    RotatingFileHandler(LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8")
]
if sys.stderr:
    _log_handlers.append(logging.StreamHandler(sys.stderr))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=_log_handlers,
)
logger = logging.getLogger("ethicalhoops")


# ==============================================================================
# Structured Output Schema (with Chain-of-Thought Reasoning)
# ==============================================================================
class QuestionResolution(BaseModel):
    reasoning: str = Field(
        default="",
        description="Brief step-by-step reasoning or deduction verifying the question and choice.",
    )
    winning_option_letter: str = Field(
        default="",
        description="The uppercase letter of the winning option: 'A', 'B', 'C', 'D', or 'E' (or empty if no question).",
    )
    question_found: bool = Field(
        description="True if an active multiple-choice question with answer options is identified on the screen, False otherwise."
    )
    answer_index: int = Field(
        description="1-based index (1-5) corresponding to the correct answer choice (1 for A, 2 for B, 3 for C, 4 for D, 5 for E). Set to 0 if no question or answer is found."
    )

    def model_post_init(self, __context: Any) -> None:
        if self.winning_option_letter and self.winning_option_letter.strip():
            letter = self.winning_option_letter.strip().upper()
            if letter in ("A", "B", "C", "D", "E"):
                computed_idx = ord(letter) - ord("A") + 1
                if self.answer_index != computed_idx:
                    self.answer_index = computed_idx
        elif self.answer_index in (1, 2, 3, 4, 5) and not self.winning_option_letter:
            self.winning_option_letter = chr(ord("A") + self.answer_index - 1)


# ==============================================================================
# Mouse & Window Utilities
# ==============================================================================
def get_cursor_position() -> Optional[Tuple[int, int]]:
    """Returns the current mouse cursor screen coordinates (x, y), or None if unavailable."""
    if sys.platform == "win32":
        try:
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return (int(pt.x), int(pt.y))
        except Exception:
            pass

    try:
        from pynput.mouse import Controller
        pos = Controller().position
        if pos is not None and len(pos) == 2:
            return (int(pos[0]), int(pos[1]))
    except Exception:
        pass
    return None


def capture_active_window() -> Optional[Image.Image]:
    """Captures only the currently focused active window rectangle on Windows."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None

        rect = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None

        left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
        width = right - left
        height = bottom - top

        # Ignore invalid or microscopic rects
        if width <= 80 or height <= 80:
            return None

        mss_factory = getattr(mss, "MSS", mss.mss)
        with mss_factory() as sct:
            bbox = {"left": left, "top": top, "width": width, "height": height}
            sct_img = sct.grab(bbox)
            return Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
    except Exception as exc:
        logger.debug("Active window capture failed: %s", exc)
        return None


def capture_screen(active_window_only: bool = False) -> Image.Image:
    """
    Captures screen in-memory without temporary files.
    If active_window_only is True, attempts to capture only the focused window.
    """
    if active_window_only:
        win_img = capture_active_window()
        if win_img is not None:
            return win_img
        logger.debug("Active window capture unavailable; falling back to full screen.")

    # Attempt primary capture using mss
    try:
        mss_factory = getattr(mss, "MSS", mss.mss)
        with mss_factory() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            sct_img = sct.grab(monitor)
            return Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
    except Exception as exc:
        logger.debug("mss screen capture failed (%s); falling back to PIL.ImageGrab", exc)

    # Fallback to PIL.ImageGrab
    try:
        img = ImageGrab.grab()
        if img is not None:
            return img
    except Exception as exc:
        logger.error("PIL.ImageGrab screen capture failed: %s", exc)
        raise RuntimeError("Unable to capture screen using available grabbers.") from exc

    raise RuntimeError("Screen capture returned empty image.")


def image_to_jpeg_part(image: Image.Image, quality: int = 85) -> types.Part:
    """Compresses PIL image into JPEG in-memory to minimize API payload & network latency."""
    buf = io.BytesIO()
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(buf, format="JPEG", quality=quality, optimize=True)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def image_to_base64_jpeg(image: Image.Image, quality: int = 85) -> str:
    """Compresses PIL image into base64 JPEG string for Claude Vision API."""
    buf = io.BytesIO()
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ==============================================================================
# Clipboard Integration
# ==============================================================================
def copy_answer_to_clipboard(result: QuestionResolution) -> bool:
    """Copies the winning option letter and reasoning to the Windows clipboard."""
    if not result.question_found or result.answer_index < 1 or result.answer_index > 5:
        return False

    letter = chr(ord("A") + result.answer_index - 1)
    text = f"Option {letter} ({result.answer_index})"
    if result.reasoning:
        text += f": {result.reasoning}"

    # Try pyperclip
    if HAS_PYPERCLIP:
        try:
            pyperclip.copy(text)
            logger.info("Answer copied to clipboard: %s", text)
            return True
        except Exception as exc:
            logger.debug("pyperclip copy failed: %s", exc)

    # Win32 ctypes clipboard fallback
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            CF_UNICODETEXT = 13
            GMEM_MOVEABLE = 0x0002

            if user32.OpenClipboard(0):
                try:
                    user32.EmptyClipboard()
                    data = text.encode("utf-16le") + b"\x00\x00"
                    h_mem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
                    if h_mem:
                        ptr = kernel32.GlobalLock(h_mem)
                        if ptr:
                            ctypes.memmove(ptr, data, len(data))
                            kernel32.GlobalUnlock(h_mem)
                            user32.SetClipboardData(CF_UNICODETEXT, h_mem)
                            logger.info("Answer copied to clipboard via Win32 API: %s", text)
                            return True
                finally:
                    user32.CloseClipboard()
        except Exception as exc:
            logger.debug("Win32 clipboard copy failed: %s", exc)

    return False


# ==============================================================================
# Multimodal Vision & Answer Resolution (Claude & Gemini)
# ==============================================================================
def update_claude_models_from_client(client: Any) -> None:
    """Discovers available models on this Anthropic account and prioritizes working models."""
    global CLAUDE_MODELS_TO_TRY, CLAUDE_MODEL
    try:
        models_page = client.models.list(limit=20)
        available_ids = [m.id for m in models_page.data]
        if available_ids:
            sonnet_models = [m for m in available_ids if "sonnet" in m]
            haiku_models = [m for m in available_ids if "haiku" in m]
            other_models = [m for m in available_ids if m not in sonnet_models and m not in haiku_models]
            prioritized = sonnet_models + haiku_models + other_models

            if prioritized:
                user_env_model = os.getenv("CLAUDE_MODEL")
                if user_env_model and user_env_model in prioritized:
                    prioritized.remove(user_env_model)
                    prioritized.insert(0, user_env_model)
                    CLAUDE_MODEL = user_env_model
                else:
                    CLAUDE_MODEL = prioritized[0]

                CLAUDE_MODELS_TO_TRY = list(dict.fromkeys(prioritized + CLAUDE_MODELS_TO_TRY))
                logger.info("Anthropic account models detected. Active: %s (fallbacks: %s)", CLAUDE_MODEL, ", ".join(CLAUDE_MODELS_TO_TRY[1:4]))
    except Exception as exc:
        logger.debug("Could not fetch models list from Anthropic: %s", exc)


def get_anthropic_client() -> Any:
    """Initializes and returns the Anthropic Client."""
    if not HAS_ANTHROPIC:
        raise ImportError(
            "The 'anthropic' package is not installed. Run: pip install anthropic"
        )
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Please provide it in your environment or in a .env file."
        )
    client = anthropic.Anthropic(api_key=api_key)
    update_claude_models_from_client(client)
    return client


def get_genai_client() -> genai.Client:
    """Initializes and returns the official google-genai Client."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set. "
            "Please provide it in your environment or in a .env file."
        )
    return genai.Client(api_key=api_key)


def determine_active_provider(cli_provider: Optional[str] = None) -> str:
    """
    Determines active provider ('claude' or 'gemini') based on CLI args and environment variables.
    Priority:
    1. Explicit CLI argument (--provider)
    2. AI_PROVIDER env var if explicitly set to 'claude' or 'gemini'
    3. Auto-detection: if ANTHROPIC_API_KEY is present -> 'claude'; else if GEMINI_API_KEY -> 'gemini'
    4. Defaults to 'claude' if ANTHROPIC_API_KEY is available, else 'gemini'
    """
    prov = (cli_provider or os.getenv("AI_PROVIDER", "auto")).strip().lower()
    if prov in ("claude", "anthropic"):
        return "claude"
    if prov in ("gemini", "google"):
        return "gemini"

    # Auto-detection
    if os.getenv("ANTHROPIC_API_KEY"):
        return "claude"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "claude"


def get_active_client(provider: Optional[str] = None) -> Tuple[str, Any]:
    """Returns a tuple of (active_provider_name, client_instance)."""
    active_prov = provider or determine_active_provider()
    if active_prov == "claude":
        return ("claude", get_anthropic_client())
    return ("gemini", get_genai_client())


def get_solver_prompts(cursor_pos: Optional[Tuple[int, int]] = None) -> Tuple[str, str]:
    """Generates the system instruction and user prompt with domain rules and cursor guidance."""
    cursor_instruction = ""
    if cursor_pos:
        # Stabilize cursor position to nearest 10px to avoid micro token jitter between captures
        stable_x = int(round(cursor_pos[0], -1))
        stable_y = int(round(cursor_pos[1], -1))
        cursor_instruction = (
            f"\nThe user's mouse cursor is currently positioned at approximate pixel coordinates (X={stable_x}, Y={stable_y}). "
            "If multiple questions are visible on screen, focus on the question nearest to the mouse cursor."
        )

    system_instruction = (
        "You are an elite academic and engineering exam assistant. Solve multiple-choice questions with rigorous accuracy.\n"
        "Key domain guidelines:\n"
        "- Units & Conversions: Carefully cancel units and verify powers (e.g. m^2 vs cm^2, prefixes k, M, G, m, u, n).\n"
        "- Dimensional Analysis: Express quantities in fundamental dimensions [M, L, T, etc.] and verify exponent balance.\n"
        "- MATLAB: Strictly simulate code logic. Remember MATLAB arrays use 1-based indexing (not 0-based), "
        "distinguish between element-wise operators (.*, ./, .^) and matrix operators (*, /, ^), "
        "and verify slicing (e.g., 1:2:end, colon operators, dimensions).\n"
        "- Statistics: Differentiate between sample formulas (divide by n-1) and population formulas (divide by N), "
        "and calculate z-scores, probabilities, and means/variances accurately.\n"
        "- Work, Energy, and Power: Apply W = F*d*cos(theta), Delta KE = W_net, P = W/t = F*v, and check signs rigorously.\n"
        "- Mechanics & Rotation: When rolling without slipping, analyze torque about the center of mass (tau = I*alpha) "
        "to find the true physical direction of static friction, rather than naively assuming friction opposes linear velocity.\n"
        "\nExecution instructions:\n"
        "1. Locate the active multiple-choice question and visible options.\n"
        f"{cursor_instruction}\n"
        "2. In the 'reasoning' field, derive the solution thoroughly step-by-step, checking arithmetic, definitions, and signs.\n"
        "3. Determine the single best answer.\n"
        "4. Determine the winning choice and set winning_option_letter to its uppercase letter ('A', 'B', 'C', 'D', or 'E') "
        "and answer_index to its corresponding 1-based index (1 for A, 2 for B, 3 for C, 4 for D, 5 for E).\n"
        "5. If no clear multiple-choice question is visible, set question_found to false, answer_index to 0, and winning_option_letter to empty string."
    )

    user_prompt = (
        "Analyze this screen capture. Identify the active multiple-choice question and choices, "
        "determine the correct answer, and return the reasoning, winning option letter, and 1-based index."
    )
    return system_instruction, user_prompt


def solve_question_with_claude(
    client: Any,
    image: Image.Image,
    cursor_pos: Optional[Tuple[int, int]] = None,
) -> QuestionResolution:
    """Passes compressed screenshot to Anthropic Claude vision model with structured output."""
    system_instruction, user_prompt = get_solver_prompts(cursor_pos=cursor_pos)
    base64_image = image_to_base64_jpeg(image)

    tool_schema = QuestionResolution.model_json_schema()
    tools = [
        {
            "name": "record_answer",
            "description": "Record the verified multiple-choice answer resolution with step-by-step reasoning.",
            "input_schema": tool_schema,
        }
    ]

    last_error: Optional[Exception] = None

    for model_name in CLAUDE_MODELS_TO_TRY:
        try:
            logger.info("Querying Claude vision model: %s...", model_name)
            messages_payload = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64_image,
                            },
                        },
                        {
                            "type": "text",
                            "text": user_prompt + "\nRecord your verified result using the record_answer tool.",
                        },
                    ],
                }
            ]

            # Use tool_choice="auto" for universal compatibility across all Claude models (including Sonnet 5-5)
            try:
                response = client.messages.create(
                    model=model_name,
                    max_tokens=1024,
                    system=system_instruction,
                    messages=messages_payload,
                    tools=tools,
                    tool_choice={"type": "auto"},
                )
            except Exception as tool_exc:
                if "tool_choice" in str(tool_exc).lower():
                    logger.debug("Model %s rejected tool_choice, retrying without tool_choice: %s", model_name, tool_exc)
                    response = client.messages.create(
                        model=model_name,
                        max_tokens=1024,
                        system=system_instruction,
                        messages=messages_payload,
                        tools=tools,
                    )
                else:
                    raise tool_exc

            # Look for structured tool call block
            for block in response.content:
                if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "record_answer":
                    return QuestionResolution.model_validate(block.input)

            # Fallback in case model replied with text block containing JSON
            for block in response.content:
                if getattr(block, "type", None) == "text" and block.text:
                    try:
                        return QuestionResolution.model_validate_json(block.text)
                    except Exception:
                        pass

            raise ValueError(f"Claude model {model_name} did not return a valid answer tool call.")
        except Exception as exc:
            err_str = str(exc).lower()
            if any(code in err_str for code in ["404", "not_found", "not found", "529", "503", "429", "overloaded", "rate_limit"]):
                logger.warning(
                    "Claude model %s returned availability/capacity error: %s. Trying fallback model...",
                    model_name,
                    exc,
                )
                last_error = exc
                continue
            raise exc

    if last_error:
        raise last_error
    raise RuntimeError("All candidate Claude models failed to resolve the question.")


def solve_question_with_gemini(
    client: Any,
    image: Image.Image,
    cursor_pos: Optional[Tuple[int, int]] = None,
) -> QuestionResolution:
    """Passes compressed screenshot to Gemini vision models with structured output."""
    system_instruction, user_prompt = get_solver_prompts(cursor_pos=cursor_pos)
    image_part = image_to_jpeg_part(image)

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=QuestionResolution,
        temperature=0.0,
    )

    last_error: Optional[Exception] = None

    for model_name in GEMINI_MODELS_TO_TRY:
        try:
            logger.info("Querying Gemini vision model: %s...", model_name)
            response = client.models.generate_content(
                model=model_name,
                contents=[image_part, user_prompt],
                config=config,
            )

            if response.parsed is not None and isinstance(response.parsed, QuestionResolution):
                return response.parsed

            if response.text:
                return QuestionResolution.model_validate_json(response.text)

            raise ValueError(f"Model {model_name} returned an empty or unparseable response.")
        except Exception as exc:
            err_str = str(exc)
            if "503" in err_str or "UNAVAILABLE" in err_str or "404" in err_str:
                logger.warning(
                    "Model %s returned temporary capacity/availability error: %s. Trying fallback model...",
                    model_name,
                    exc,
                )
                last_error = exc
                continue
            raise exc

    if last_error:
        raise last_error
    raise RuntimeError("All candidate models failed to resolve the question.")


def solve_question_from_image(
    client: Any,
    image: Image.Image,
    cursor_pos: Optional[Tuple[int, int]] = None,
    provider: Optional[str] = None,
) -> QuestionResolution:
    """
    Passes compressed screenshot to AI vision models with structured output.
    Dispatches to Anthropic Claude or Google Gemini based on client type or provider.
    """
    is_claude = False
    if provider:
        is_claude = provider.lower() in ("claude", "anthropic")
    elif HAS_ANTHROPIC and isinstance(client, anthropic.Anthropic):
        is_claude = True
    elif hasattr(client, "messages") and not hasattr(client, "models"):
        is_claude = True

    if is_claude:
        return solve_question_with_claude(client, image, cursor_pos=cursor_pos)
    return solve_question_with_gemini(client, image, cursor_pos=cursor_pos)


# ==============================================================================
# Hardware LED Signaling (Caps Lock, Scroll Lock, Num Lock)
# ==============================================================================
def is_capslock_on() -> bool:
    """Returns True if the active signal key LED is currently toggled on, False otherwise."""
    if sys.platform == "win32":
        try:
            return bool(ctypes.windll.user32.GetKeyState(ACTIVE_SIGNAL_KEY["vk"]) & 1)
        except Exception:
            pass
    return False


is_signal_key_on = is_capslock_on


def _toggle_capslock() -> None:
    """Simulates a single virtual press and release of the active signal key."""
    vk = ACTIVE_SIGNAL_KEY["vk"]
    scan = ACTIVE_SIGNAL_KEY["scan"]
    flags = KEYEVENTF_EXTENDEDKEY if ACTIVE_SIGNAL_KEY["extended"] else 0

    if sys.platform == "win32":
        try:
            ctypes.windll.user32.keybd_event(vk, scan, flags, 0)
            time.sleep(0.01)
            ctypes.windll.user32.keybd_event(vk, scan, flags | KEYEVENTF_KEYUP, 0)
            return
        except Exception as exc:
            logger.debug("Win32 keybd_event failed (%s); falling back to pynput", exc)

    # Fallback using pynput Controller
    _kb_controller.press(ACTIVE_SIGNAL_KEY["pynput_key"])
    time.sleep(0.01)
    _kb_controller.release(ACTIVE_SIGNAL_KEY["pynput_key"])


_toggle_signal_key = _toggle_capslock


def flash_capslock(count: int) -> None:
    """
    Flashes the physical keyboard LED exactly `count` times.
    Each visible flash requires TWO virtual key presses:
      Press 1 -> turns LED ON -> sleep FLASH_ON_DURATION
      Press 2 -> turns LED OFF -> sleep FLASH_OFF_DURATION
    The user's original key state is always safely restored.
    """
    if count <= 0:
        logger.warning("flash_capslock called with count <= 0 (%d), ignoring.", count)
        return

    logger.info("Flashing %s LED %d time(s)...", ACTIVE_SIGNAL_KEY["name"], count)
    initial_state = is_capslock_on()

    try:
        for i in range(count):
            # Press 1: Turn LED ON
            _toggle_capslock()
            time.sleep(FLASH_ON_DURATION)

            # Press 2: Turn LED OFF
            _toggle_capslock()
            if i < count - 1:
                time.sleep(FLASH_OFF_DURATION)
    finally:
        # Guarantee keyboard state is restored to original
        if is_capslock_on() != initial_state:
            _toggle_capslock()


flash_signal_key = flash_capslock


def flash_error_flutter() -> None:
    """
    Flashes the active LED rapidly (2 fast pulses) to indicate
    that no question was detected or an API/capture error occurred.
    """
    logger.info("Signaling error flutter via %s...", ACTIVE_SIGNAL_KEY["name"])
    initial_state = is_capslock_on()

    try:
        for _ in range(2):
            _toggle_capslock()
            time.sleep(FLUTTER_DURATION)
            _toggle_capslock()
            time.sleep(FLUTTER_DURATION)
    finally:
        if is_capslock_on() != initial_state:
            _toggle_capslock()


# ==============================================================================
# Console Window Control (Hide from Desktop / Dock)
# ==============================================================================
def get_console_window_handle() -> int:
    """Returns the HWND of the console window, or 0 if none or non-Windows."""
    if sys.platform == "win32":
        try:
            return ctypes.windll.kernel32.GetConsoleWindow()
        except Exception:
            pass
    return 0


def hide_console() -> bool:
    """
    Hides the console window so it is not visible on desktop or dock/taskbar.
    The script continues running silently in the background.
    """
    hwnd = get_console_window_handle()
    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, SW_HIDE)
        logger.info("Console window hidden into background.")
        return True
    return False


def show_console() -> bool:
    """Restores or dynamically allocates the console window to the desktop and dock/taskbar."""
    hwnd = get_console_window_handle()
    if not hwnd and sys.platform == "win32":
        # If running under pythonw.exe without a console window, allocate one on demand!
        try:
            if ctypes.windll.kernel32.AllocConsole():
                sys.stdout = open("CONOUT$", "w", encoding="utf-8")
                sys.stderr = open("CONOUT$", "w", encoding="utf-8")
                stream_handler = logging.StreamHandler(sys.stderr)
                stream_handler.setFormatter(
                    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
                )
                logger.addHandler(stream_handler)
                hwnd = get_console_window_handle()
                print("=" * 60)
                print("EthicalHoops Debug Console Attached!")
                print(f"Log file : {LOG_FILE}")
                print(f"Hotkeys  : Screen={TRIGGER_HOTKEY} | Window={TRIGGER_WINDOW_HOTKEY} | Toggle={HIDE_HOTKEY} | Exit={EXIT_HOTKEY}")
                print("=" * 60)
        except Exception as exc:
            logger.debug("Failed to allocate console: %s", exc)

    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, SW_SHOW)
        try:
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass
        logger.info("Console window restored.")
        return True
    return False


def toggle_console() -> None:
    """Toggles console window visibility between hidden and visible."""
    hwnd = get_console_window_handle()
    if not hwnd:
        show_console()
        return
    try:
        is_visible = bool(ctypes.windll.user32.IsWindowVisible(hwnd))
        if is_visible:
            hide_console()
        else:
            show_console()
    except Exception as exc:
        logger.debug("Failed to toggle console window: %s", exc)


# ==============================================================================
# Background System Tray Icon
# ==============================================================================
_tray_icon: Optional[Any] = None


def create_tray_image() -> Image.Image:
    """Generates a stylish basketball / hoop themed icon for the system tray."""
    img = Image.new("RGBA", (64, 64), color=(0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Orange basketball circle
    d.ellipse((4, 4, 60, 60), fill=(245, 130, 32), outline=(30, 30, 30), width=3)
    # Basketball seam lines
    d.line((4, 32, 60, 32), fill=(30, 30, 30), width=3)
    d.line((32, 4, 32, 60), fill=(30, 30, 30), width=3)
    d.arc((14, 4, 50, 60), start=270, end=90, fill=(30, 30, 30), width=2)
    d.arc((14, 4, 50, 60), start=90, end=270, fill=(30, 30, 30), width=2)
    return img


def setup_system_tray(
    stop_event: threading.Event,
    trigger_callback: Any,
    client: Optional[Any] = None,
) -> Optional[Any]:
    """Initializes and runs a detached Windows system tray icon."""
    global _tray_icon
    if not HAS_PYSTRAY:
        return None

    def on_solve(icon, item):
        threading.Thread(target=trigger_callback, kwargs={"active_window_only": False}, daemon=True).start()

    def on_solve_window(icon, item):
        threading.Thread(target=trigger_callback, kwargs={"active_window_only": True}, daemon=True).start()

    def on_toggle_win(icon, item):
        toggle_console()

    def on_open_log(icon, item):
        try:
            if sys.platform == "win32":
                os.startfile(LOG_FILE)
            else:
                import subprocess
                subprocess.Popen(["xdg-open", LOG_FILE])
        except Exception as exc:
            logger.error("Could not open log file: %s", exc)

    def on_exit(icon, item):
        logger.info("Exit requested from System Tray.")
        stop_event.set()
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Solve Full Screen (Ctrl+Shift+X)", on_solve),
        pystray.MenuItem("Solve Focused Window (Ctrl+Shift+Z)", on_solve_window),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Toggle Console (Ctrl+Shift+H)", on_toggle_win),
        pystray.MenuItem("Open Log File", on_open_log),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Exit EthicalHoops", on_exit),
    )

    try:
        icon = pystray.Icon("EthicalHoops", create_tray_image(), "EthicalHoops", menu)
        icon.run_detached()
        _tray_icon = icon
        logger.info("System tray icon started successfully.")
        return icon
    except Exception as exc:
        logger.debug("System tray initialization failed: %s", exc)
        return None


# ==============================================================================
# Pipeline Execution
# ==============================================================================
def process_screen_and_signal(
    client: Optional[Any] = None,
    active_window_only: bool = False,
    provider: Optional[str] = None,
) -> None:
    """Full execution pipeline: capture screen -> resolve answer -> copy to clipboard -> flash LED."""
    mode_name = "focused window" if active_window_only else "full screen"
    logger.info("Trigger activated (%s). Capturing...", mode_name)

    cursor_pos = get_cursor_position()
    if cursor_pos:
        logger.debug("Mouse cursor detected at: X=%d, Y=%d", cursor_pos[0], cursor_pos[1])

    try:
        image = capture_screen(active_window_only=active_window_only)
    except Exception as exc:
        logger.error("Screen capture failed: %s", exc)
        flash_error_flutter()
        return

    active_prov = provider
    if client is None:
        try:
            active_prov, client = get_active_client(provider)
        except Exception as exc:
            logger.error("Failed to initialize AI client: %s", exc)
            flash_error_flutter()
            return
    elif not active_prov:
        if (HAS_ANTHROPIC and isinstance(client, anthropic.Anthropic)) or (
            hasattr(client, "messages") and not hasattr(client, "models")
        ):
            active_prov = "claude"
        else:
            active_prov = "gemini"

    prov_display = "Claude" if active_prov == "claude" else "Gemini"
    logger.info("Screen captured (%dx%d). Processing with %s...", image.width, image.height, prov_display)

    try:
        result = solve_question_from_image(client, image, cursor_pos=cursor_pos, provider=active_prov)
    except Exception as exc:
        logger.error("Failed to resolve question via %s API: %s", prov_display, exc)
        flash_error_flutter()
        return

    logger.info(
        "%s response: question_found=%s, answer_index=%d, reasoning=%s",
        prov_display,
        result.question_found,
        result.answer_index,
        result.reasoning or "N/A",
    )

    if not result.question_found or result.answer_index < 1 or result.answer_index > 5:
        logger.warning(
            "Question not detected or answer index out of range (1-5). Triggering error flutter."
        )
        flash_error_flutter()
        return

    letter = chr(ord("A") + result.answer_index - 1)
    logger.info("Selected Option: %s (%d). Signalling via %s...", letter, result.answer_index, ACTIVE_SIGNAL_KEY["name"])

    # Optional stealth clipboard copy
    if ENABLE_CLIPBOARD:
        copy_answer_to_clipboard(result)

    # Flash the physical hardware LED
    flash_capslock(result.answer_index)


# ==============================================================================
# Main & Background Listener
# ==============================================================================
def main() -> None:
    global ACTIVE_SIGNAL_KEY, FLASH_ON_DURATION, FLASH_OFF_DURATION, FLUTTER_DURATION, ENABLE_CLIPBOARD
    global CLAUDE_MODEL, MODEL_NAME, GEMINI_MODEL, AI_PROVIDER

    parser = argparse.ArgumentParser(
        description="EthicalHoops: High-performance silent screen question solver with hardware LED signaling."
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "claude", "gemini"],
        help="AI provider to use: auto, claude (Anthropic), or gemini (Google).",
    )
    parser.add_argument(
        "--claude-model",
        help="Claude model name override (default: claude-3-5-sonnet-20241022).",
    )
    parser.add_argument(
        "--gemini-model",
        help="Gemini model name override (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--test-flash",
        type=int,
        nargs="?",
        const=3,
        help="Test hardware LED flashing for N times (default: 3) and exit.",
    )
    parser.add_argument(
        "--test-flutter",
        action="store_true",
        help="Test rapid error flutter flashing and exit.",
    )
    parser.add_argument(
        "--test-screen",
        action="store_true",
        help="Test in-memory screen capture, report dimensions, and exit.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run screen capture, answer resolution, and signaling once, then exit.",
    )
    parser.add_argument(
        "--active-window",
        action="store_true",
        help="Crop capture to active focused window rather than entire display.",
    )
    parser.add_argument(
        "--hide",
        action="store_true",
        help="Immediately hide the console window from screen and dock upon starting.",
    )
    parser.add_argument(
        "--auto-hide",
        type=float,
        metavar="SECONDS",
        help="Automatically hide the console window after SECONDS (e.g., --auto-hide 3).",
    )
    parser.add_argument(
        "--signal-key",
        choices=["caps", "scroll", "num"],
        help="Keyboard LED to use for signaling: caps (Caps Lock), scroll (Scroll Lock), or num (Num Lock).",
    )
    parser.add_argument(
        "--speed",
        choices=["fast", "normal"],
        help="Flashing speed cadence: fast (~1.3s total) or normal (~3.0s total).",
    )
    parser.add_argument(
        "--no-clipboard",
        action="store_true",
        help="Disable automatic clipboard copying of the winning option.",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable system tray icon.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    args = parser.parse_args()

    # Load environment variables
    load_dotenv()

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    # CLI Overrides
    if args.provider:
        AI_PROVIDER = args.provider

    if args.claude_model:
        CLAUDE_MODEL = args.claude_model
        if args.claude_model not in CLAUDE_MODELS_TO_TRY:
            CLAUDE_MODELS_TO_TRY.insert(0, args.claude_model)

    if args.gemini_model:
        MODEL_NAME = args.gemini_model
        GEMINI_MODEL = args.gemini_model
        if args.gemini_model not in GEMINI_MODELS_TO_TRY:
            GEMINI_MODELS_TO_TRY.insert(0, args.gemini_model)
            MODELS_TO_TRY.insert(0, args.gemini_model)

    active_provider = determine_active_provider(args.provider)

    if args.signal_key:
        key_map = {"caps": "CAPS_LOCK", "scroll": "SCROLL_LOCK", "num": "NUM_LOCK"}
        ACTIVE_SIGNAL_KEY = SIGNAL_KEY_CONFIGS[key_map[args.signal_key]]

    if args.speed:
        if args.speed == "normal":
            FLASH_ON_DURATION = 0.25
            FLASH_OFF_DURATION = 0.35
            FLUTTER_DURATION = 0.08
        else:
            FLASH_ON_DURATION = 0.12
            FLASH_OFF_DURATION = 0.15
            FLUTTER_DURATION = 0.06

    if args.no_clipboard:
        ENABLE_CLIPBOARD = False

    # Diagnostic modes
    if args.test_flash is not None:
        print(f"Testing {ACTIVE_SIGNAL_KEY['name']} LED flash ({args.test_flash} times)...")
        flash_signal_key(args.test_flash)
        print("Done.")
        return

    if args.test_flutter:
        print(f"Testing {ACTIVE_SIGNAL_KEY['name']} LED error flutter...")
        flash_error_flutter()
        print("Done.")
        return

    if args.test_screen:
        print("Testing in-memory screen capture...")
        img = capture_screen(active_window_only=args.active_window)
        print(f"Success! Captured display: {img.width}x{img.height} pixels (format: {img.format or 'RAW'}).")
        return

    if args.once:
        print(f"Running one-time screen question resolution with {active_provider.upper()}...")
        process_screen_and_signal(active_window_only=args.active_window, provider=active_provider)
        print("Execution finished.")
        return

    # Background hotkey listener mode
    print("=" * 60)
    print("""
        ⣠⣤⣤⣤⡤⢤⣤⣤⣤⣤⣤⣄⣀⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⣠⣿⡿⣟⠯⡒⢯⣽⣓⣒⢾⣯⣭⣿⣿⠿⠭⠭⣯⣷⣦⡀⠀⠀⠀
⠀⠀⠀⠀⣰⣿⣯⣞⣕⣽⠾⠿⠿⠿⢿⣏⣿⣿⣿⡗⣽⣿⣿⣷⡝⣿⣿⡆⠀⠀
⠀⠀⠀⣀⣛⠛⢿⣛⢝⢁⣀⣀⣀⠓⠶⠈⣿⣿⡿⠗⠉⠁⢀⣀⣹⣛⣛⣳⢄⠀
⠀⡔⡾⢁⣴⡆⢦⣬⣙⣛⣋⣤⣿⣿⣷⣾⣿⣿⣿⡆⢿⣿⡟⠻⠛⡉⣍⣲⢱⠁
⠀⣇⣇⢸⣉⡀⢦⣌⡙⠻⠿⣯⣭⣥⠡⡤⠿⢿⣿⣿⡆⠉⡻⢿⣿⠇⢻⣟⠼⠀
⠀⠈⠪⣴⣿⣧⡀⢉⠛⠘⢶⣦⣬⠉⣀⠓⠿⠿⠯⢉⣴⠿⠿⠓⡁⡄⠀⣿⠃⠀
⠀⠀⠀⠙⣿⣿⣷⣌⠻⢠⣤⣀⠉⠐⠛⠿⠿⠰⠶⠦⠰⠶⠇⠘⠃⠁⠀⣿⠀⠀
⠀⠀⠀⠀⠘⢿⣿⣿⣷⣌⠻⢿⠇⣼⣶⣦⡄⣄⣀⡀⢀⡀⢀⡀⡀⠀⢠⣿⠀⠀
⠀⠀⠀⠀⠀⠀⠙⠯⣛⠭⣻⠶⣬⣉⣛⠛⠃⠿⠿⠃⠿⠃⠚⣀⣁⣤⣾⣿⡀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠙⠒⠯⣶⣋⡽⢛⣿⣯⣿⣭⣭⡿⢿⣿⣻⣾⢟⣿⡇⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠛⠿⠿⣶⣾⣿⣿⣿⣭⣭⣭⣶⣿⡿⠁⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠙⠛⠛⠛⠛⠋⠁⠀⠀⠀
            """)
    print("=" * 60)
    print("EthicalHoops Pro is running in the background.")
    print(f" - Full screen solve   : {TRIGGER_HOTKEY}")
    print(f" - Focused window solve : {TRIGGER_WINDOW_HOTKEY}")
    print(f" - Toggle debug window  : {HIDE_HOTKEY}")
    print(f" - Exit hotkey          : {EXIT_HOTKEY}")
    print(f" - AI Provider          : {active_provider.upper()} ({'Anthropic' if active_provider == 'claude' else 'Google'})")
    if active_provider == "claude":
        print(f" - Primary model        : {CLAUDE_MODEL}")
        if len(CLAUDE_MODELS_TO_TRY) > 1:
            print(f" - Fallback models      : {', '.join(CLAUDE_MODELS_TO_TRY[1:])}")
    else:
        print(f" - Primary model        : {MODEL_NAME}")
        if len(GEMINI_MODELS_TO_TRY) > 1:
            print(f" - Fallback models      : {', '.join(GEMINI_MODELS_TO_TRY[1:])}")
    print(f" - Signaling LED        : {ACTIVE_SIGNAL_KEY['name']}")
    print(f" - Flash cadence        : {FLASH_SPEED_MODE.upper()} ({FLASH_ON_DURATION}s / {FLASH_OFF_DURATION}s)")
    print(f" - Clipboard sync       : {'ENABLED' if ENABLE_CLIPBOARD else 'DISABLED'}")
    print("=" * 60)
    print("-" * 60)
    print(">> Press [Enter] to hide this window (it will stay running silently).")
    print(f">> Press {HIDE_HOTKEY} at any time to unhide or re-hide.")
    print("-" * 60)

    # Initialize persistent warm client
    persistent_client: Optional[Any] = None
    if active_provider == "claude":
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                persistent_client = get_anthropic_client()
                logger.info("Persistent warm Anthropic Claude API client initialized (%s).", CLAUDE_MODEL)
            except Exception as exc:
                logger.warning("Could not initialize persistent Claude client: %s", exc)
        else:
            logger.warning(
                "ANTHROPIC_API_KEY is not set in environment or .env! "
                "Questions will fail until an Anthropic API key is provided, or switch to Gemini."
            )
    else:
        if os.getenv("GEMINI_API_KEY"):
            try:
                persistent_client = get_genai_client()
                logger.info("Persistent warm Gemini API client initialized (%s).", MODEL_NAME)
            except Exception as exc:
                logger.warning("Could not initialize persistent Gemini client: %s", exc)
        else:
            logger.warning(
                "GEMINI_API_KEY is not set in environment or .env! "
                "Questions will fail until an API key is provided."
            )

    # Event used to signal clean shutdown
    stop_event = threading.Event()

    # Background worker to handle the interactive hide prompt and auto-hide
    def prompt_hide_worker():
        try:
            if args.hide:
                hide_console()
                return

            auto_hide_sec = args.auto_hide
            if auto_hide_sec is None and os.getenv("AUTO_HIDE_SECONDS"):
                try:
                    auto_hide_sec = float(os.getenv("AUTO_HIDE_SECONDS"))
                except ValueError:
                    auto_hide_sec = None

            if auto_hide_sec is not None and auto_hide_sec >= 0:
                print(f">> Auto-hiding window in {auto_hide_sec} second(s)...")
                if not stop_event.wait(auto_hide_sec):
                    hide_console()
                return

            if sys.stdin and sys.stdin.isatty():
                sys.stdin.readline()
                hide_console()
        except Exception:
            pass

    threading.Thread(target=prompt_hide_worker, daemon=True, name="HidePromptWorker").start()

    def run_worker_pipeline(active_window_only: bool = False):
        if not processing_lock.acquire(blocking=False):
            logger.warning("Trigger hotkey pressed, but a previous request is already in progress.")
            return

        def worker():
            try:
                process_screen_and_signal(
                    client=persistent_client,
                    active_window_only=active_window_only,
                    provider=active_provider,
                )
            except Exception as exc:
                logger.error("Unhandled exception in worker thread: %s", exc, exc_info=True)
                flash_error_flutter()
            finally:
                processing_lock.release()

        threading.Thread(target=worker, daemon=True, name="EthicalHoopsWorker").start()

    def on_full_screen_trigger():
        run_worker_pipeline(active_window_only=False)

    def on_window_trigger():
        run_worker_pipeline(active_window_only=True)

    def on_exit_pressed():
        logger.info("Exit hotkey pressed (%s). Terminating EthicalHoops...", EXIT_HOTKEY)
        stop_event.set()
        if _tray_icon:
            try:
                _tray_icon.stop()
            except Exception:
                pass

    # Optional background system tray icon
    if ENABLE_TRAY and not args.no_tray:
        setup_system_tray(
            stop_event=stop_event,
            trigger_callback=run_worker_pipeline,
            client=persistent_client,
        )

    # Register global hotkeys
    hotkey_bindings = {
        TRIGGER_HOTKEY: on_full_screen_trigger,
        TRIGGER_WINDOW_HOTKEY: on_window_trigger,
        EXIT_HOTKEY: on_exit_pressed,
        HIDE_HOTKEY: toggle_console,
    }

    try:
        with keyboard.GlobalHotKeys(hotkey_bindings) as hotkeys_listener:
            while not stop_event.is_set():
                time.sleep(0.2)
            hotkeys_listener.stop()
    except Exception as exc:
        logger.error("Failed to start global hotkey listener: %s", exc)
        sys.exit(1)

    print("EthicalHoops shutdown cleanly.")


if __name__ == "__main__":
    main()
