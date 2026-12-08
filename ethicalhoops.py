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
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-4-carbon")
GEMINI_MODEL = MODEL_NAME

# Candidate models to try in order
MODELS_TO_TRY = list(
    dict.fromkeys([
        MODEL_NAME,
        "gemini-4-carbon",
        "gemini-4-hydrogen",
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
    # 'fast' mode: snappy ~1.5s total signaling time for option 5
    FLASH_ON_DURATION = float(os.getenv("FLASH_ON_DURATION", "0.12"))
    FLASH_OFF_DURATION = float(os.getenv("FLASH_OFF_DURATION", "0.22"))
    FLUTTER_DURATION = float(os.getenv("FLUTTER_DURATION", "0.06"))

# Signaling Key: 'CAPS_LOCK', 'SCROLL_LOCK', or 'NUM_LOCK'
SIGNAL_KEY_NAME = os.getenv("SIGNAL_KEY", "CAPS_LOCK").upper()

# Feature toggles
ENABLE_CLIPBOARD = os.getenv("ENABLE_CLIPBOARD", "true").lower() in ("true", "1", "yes")
ENABLE_TRAY = os.getenv("ENABLE_TRAY", "true").lower() in ("true", "1", "yes")

# Reliability & Failover Settings
API_TIMEOUT_SECONDS = max(3.0, float(os.getenv("API_TIMEOUT_SECONDS", "20.0")))
ENABLE_PROVIDER_FAILOVER = os.getenv("ENABLE_PROVIDER_FAILOVER", "true").lower() in ("true", "1", "yes")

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
_REASONING_ANSWER_PATTERN = re.compile(
    r"(?:"
    r"i\s+mislabeled[^.]*?(?:option|choice|answer\s+is)\s+([A-E])\b|"
    r"(?:the\s+)?(?:correct\s+)?(?:answer|choice)\s+is\s+(?:option\s+|choice\s+)?([A-E])(?:\s*[\.\,\!\)]|$)|"
    r"(?:which\s+is|this\s+matches|matches)\s+(?:option|choice)\s+([A-E])(?:\s*[\.\,\!\)]|$)|"
    r"(?:^|[\.\;\!\n,]\s*|\bso\s+|\btherefore\s+|\bthus\s+)(?:option\s+|choice\s+)?([A-E])\s+is\s+the\s+(?:correct\s+)?(?:answer|choice)\b"
    r")",
    re.IGNORECASE,
)


def _extract_reasoning_option_letter(reasoning: str) -> Optional[str]:
    """
    Extracts an explicit final option letter ('A'-'E') from reasoning text only when
    unambiguously stated as the final conclusion or explicit self-correction.
    """
    if not reasoning:
        return None
    matches = [next(g for g in m.groups() if g) for m in _REASONING_ANSWER_PATTERN.finditer(reasoning)]
    return matches[-1].upper() if matches else None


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

        # Safeguard: if reasoning ends with an explicit self-correction/conclusion that
        # contradicts a prematurely emitted answer_index/letter, trust the final reasoning.
        if self.question_found and self.reasoning:
            inferred_letter = _extract_reasoning_option_letter(self.reasoning)
            if inferred_letter in ("A", "B", "C", "D", "E"):
                inferred_idx = ord(inferred_letter) - ord("A") + 1
                if self.answer_index != inferred_idx:
                    logger.warning(
                        "Reasoning conclusion (%s) contradicted premature answer %s (%d); auto-correcting to %s (%d).",
                        inferred_letter,
                        self.winning_option_letter or "?",
                        self.answer_index,
                        inferred_letter,
                        inferred_idx,
                    )
                    self.winning_option_letter = inferred_letter
                    self.answer_index = inferred_idx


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
    """Copies the winning option letter to the Windows clipboard."""
    if not result.question_found or result.answer_index < 1 or result.answer_index > 5:
        return False

    text = chr(ord("A") + result.answer_index - 1)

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
def has_provider_credentials(provider: str) -> bool:
    """Returns True if the required SDK and API key for the given provider are available."""
    prov = provider.strip().lower()
    if prov in ("claude", "anthropic"):
        return HAS_ANTHROPIC and bool(os.getenv("ANTHROPIC_API_KEY"))
    if prov in ("gemini", "google"):
        return bool(os.getenv("GEMINI_API_KEY"))
    return False


def update_claude_models_from_client(client: Any) -> None:
    """Discovers available models on this Anthropic account and prioritizes working models."""
    global CLAUDE_MODELS_TO_TRY, CLAUDE_MODEL
    try:
        models_page = client.models.list(limit=20, timeout=min(5.0, API_TIMEOUT_SECONDS))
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
    """Initializes and returns the Anthropic Client with explicit timeout."""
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
    # Use max_retries=0 so our own timeout/model/provider failover logic controls latency
    client = anthropic.Anthropic(
        api_key=api_key,
        timeout=API_TIMEOUT_SECONDS,
        max_retries=0,
    )
    update_claude_models_from_client(client)
    return client


def get_genai_client() -> genai.Client:
    """Initializes and returns the official google-genai Client with explicit timeout."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY environment variable is not set. "
            "Please provide it in your environment or in a .env file."
        )
    http_options = types.HttpOptions(
        timeout=int(API_TIMEOUT_SECONDS * 1000),
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key, http_options=http_options)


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


def _classify_api_error(exc: Exception) -> Tuple[bool, bool]:
    """
    Classifies an API exception into (is_retryable_with_next_model, is_timeout_or_network).
    Helps prevent wedging on flaky Wi-Fi while still cascading on 404/429/503/529.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return (False, True)

    if HAS_ANTHROPIC:
        timeout_cls = getattr(anthropic, "APITimeoutError", None)
        conn_cls = getattr(anthropic, "APIConnectionError", None)
        if timeout_cls and isinstance(exc, timeout_cls):
            return (False, True)
        if conn_cls and isinstance(exc, conn_cls):
            return (False, True)

    err_str = str(exc).lower()
    network_markers = (
        "timeout",
        "timed out",
        "readtimeout",
        "connecttimeout",
        "connection",
        "connecterror",
        "remoteprotocolerror",
        "network",
        "name resolution",
        "getaddrinfo",
        "eof",
        "reset by peer",
    )
    if any(marker in err_str for marker in network_markers):
        return (False, True)

    retryable_markers = (
        "404",
        "not_found",
        "not found",
        "529",
        "503",
        "502",
        "504",
        "500",
        "429",
        "unavailable",
        "overloaded",
        "rate_limit",
        "resource_exhausted",
        "internal_server_error",
        "did not return a valid answer tool call",
    )
    if any(marker in err_str for marker in retryable_markers):
        return (True, False)

    return (False, False)


def solve_question_with_claude(
    client: Any,
    image: Image.Image,
    cursor_pos: Optional[Tuple[int, int]] = None,
    models: Optional[Sequence[str]] = None,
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
    deadline = time.monotonic() + max(API_TIMEOUT_SECONDS * 1.5, API_TIMEOUT_SECONDS + 5.0)
    did_quick_network_retry = False

    def _call_claude_model(model_name: str) -> Any:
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
            return client.messages.create(
                model=model_name,
                max_tokens=4096,
                system=system_instruction,
                messages=messages_payload,
                tools=tools,
                tool_choice={"type": "auto"},
            )
        except Exception as tool_exc:
            if "tool_choice" in str(tool_exc).lower():
                logger.debug("Model %s rejected tool_choice, retrying without tool_choice: %s", model_name, tool_exc)
                return client.messages.create(
                    model=model_name,
                    max_tokens=4096,
                    system=system_instruction,
                    messages=messages_payload,
                    tools=tools,
                )
            raise tool_exc

    def _parse_claude_response(model_name: str, response: Any) -> QuestionResolution:
        text_blocks = [
            block.text.strip()
            for block in response.content
            if getattr(block, "type", None) == "text" and getattr(block, "text", None)
        ]
        pre_tool_text = "\n".join(text_blocks).strip()

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "record_answer":
                payload = dict(block.input) if isinstance(block.input, dict) else block.input
                if isinstance(payload, dict) and not payload.get("reasoning") and pre_tool_text:
                    payload["reasoning"] = pre_tool_text
                return QuestionResolution.model_validate(payload)

        for text in text_blocks:
            try:
                return QuestionResolution.model_validate_json(text)
            except Exception:
                # Extract embedded JSON block if wrapped in prose/markdown fences
                json_match = re.search(r"\{.*\}", text, re.DOTALL)
                if json_match:
                    try:
                        return QuestionResolution.model_validate_json(json_match.group(0))
                    except Exception:
                        pass

        # Last-resort extraction if Claude answered in plain text without invoking tool_use
        if pre_tool_text:
            inferred_letter = _extract_reasoning_option_letter(pre_tool_text)
            if inferred_letter in ("A", "B", "C", "D", "E"):
                inferred_idx = ord(inferred_letter) - ord("A") + 1
                logger.warning(
                    "Claude model %s omitted tool_use block; extracted option %s (%d) from text response.",
                    model_name,
                    inferred_letter,
                    inferred_idx,
                )
                return QuestionResolution(
                    reasoning=pre_tool_text,
                    winning_option_letter=inferred_letter,
                    question_found=True,
                    answer_index=inferred_idx,
                )
            logger.debug("Claude %s non-tool text response could not be parsed: %s", model_name, pre_tool_text[:200])

        block_types = [getattr(b, "type", type(b).__name__) for b in response.content]
        stop_reason = getattr(response, "stop_reason", "unknown")
        logger.warning(
            "Claude %s omitted record_answer tool_use (stop_reason=%s, blocks=%s).",
            model_name,
            stop_reason,
            block_types,
        )
        raise ValueError(f"Claude model {model_name} did not return a valid answer tool call.")

    candidate_models = list(models) if models is not None else CLAUDE_MODELS_TO_TRY
    for model_name in candidate_models:
        if last_error is not None and time.monotonic() >= deadline:
            logger.warning("Claude time budget (%.1fs) reached; stopping further model fallbacks.", API_TIMEOUT_SECONDS * 1.5)
            break

        attempt_start = time.monotonic()
        try:
            logger.info("Querying Claude vision model: %s...", model_name)
            response = _call_claude_model(model_name)
            return _parse_claude_response(model_name, response)
        except Exception as exc:
            elapsed = time.monotonic() - attempt_start
            is_retryable_model, is_network = _classify_api_error(exc)

            if is_network:
                last_error = exc
                # Retry once quickly only if it failed fast (brief Wi-Fi hiccup) and we still have budget
                if not did_quick_network_retry and elapsed < min(4.0, API_TIMEOUT_SECONDS * 0.5) and time.monotonic() < deadline:
                    did_quick_network_retry = True
                    logger.warning("Transient network error on %s (%s). Retrying once...", model_name, exc)
                    time.sleep(0.3)
                    try:
                        response = _call_claude_model(model_name)
                        return _parse_claude_response(model_name, response)
                    except Exception as retry_exc:
                        last_error = retry_exc
                logger.warning("Claude network/timeout failure (%s); aborting Claude cascade to avoid lock hang.", last_error)
                raise last_error

            if is_retryable_model:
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
    models: Optional[Sequence[str]] = None,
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
    deadline = time.monotonic() + max(API_TIMEOUT_SECONDS * 1.5, API_TIMEOUT_SECONDS + 5.0)
    did_quick_network_retry = False

    def _call_gemini_model(model_name: str) -> Any:
        return client.models.generate_content(
            model=model_name,
            contents=[image_part, user_prompt],
            config=config,
        )

    def _parse_gemini_response(model_name: str, response: Any) -> QuestionResolution:
        if response.parsed is not None and isinstance(response.parsed, QuestionResolution):
            return response.parsed
        if response.text:
            return QuestionResolution.model_validate_json(response.text)
        raise ValueError(f"Model {model_name} returned an empty or unparseable response.")

    candidate_models = list(models) if models is not None else GEMINI_MODELS_TO_TRY
    for model_name in candidate_models:
        if last_error is not None and time.monotonic() >= deadline:
            logger.warning("Gemini time budget (%.1fs) reached; stopping further model fallbacks.", API_TIMEOUT_SECONDS * 1.5)
            break

        attempt_start = time.monotonic()
        try:
            logger.info("Querying Gemini vision model: %s...", model_name)
            response = _call_gemini_model(model_name)
            return _parse_gemini_response(model_name, response)
        except Exception as exc:
            elapsed = time.monotonic() - attempt_start
            is_retryable_model, is_network = _classify_api_error(exc)

            if is_network:
                last_error = exc
                if not did_quick_network_retry and elapsed < min(4.0, API_TIMEOUT_SECONDS * 0.5) and time.monotonic() < deadline:
                    did_quick_network_retry = True
                    logger.warning("Transient Gemini network error on %s (%s). Retrying once...", model_name, exc)
                    time.sleep(0.3)
                    try:
                        response = _call_gemini_model(model_name)
                        return _parse_gemini_response(model_name, response)
                    except Exception as retry_exc:
                        last_error = retry_exc
                logger.warning("Gemini network/timeout failure (%s); aborting Gemini cascade to avoid lock hang.", last_error)
                raise last_error

            if is_retryable_model:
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
    models: Optional[Sequence[str]] = None,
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
        return solve_question_with_claude(client, image, cursor_pos=cursor_pos, models=models)
    return solve_question_with_gemini(client, image, cursor_pos=cursor_pos, models=models)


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
    fallback_client: Optional[Any] = None,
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
    if client is not None and not active_prov:
        if (HAS_ANTHROPIC and isinstance(client, anthropic.Anthropic)) or (
            hasattr(client, "messages") and not hasattr(client, "models")
        ):
            active_prov = "claude"
        else:
            active_prov = "gemini"
    elif not active_prov:
        active_prov = determine_active_provider(provider)

    secondary_prov = "gemini" if active_prov == "claude" else "claude"
    can_failover = ENABLE_PROVIDER_FAILOVER and (
        fallback_client is not None or has_provider_credentials(secondary_prov)
    )

    clients_by_provider: Dict[str, Any] = {}
    if client is not None:
        clients_by_provider[active_prov] = client
    if fallback_client is not None:
        clients_by_provider[secondary_prov] = fallback_client

    def _get_models_for_provider(prov: str) -> List[str]:
        if prov == "claude":
            return list(CLAUDE_MODELS_TO_TRY) if CLAUDE_MODELS_TO_TRY else [CLAUDE_MODEL]
        return list(GEMINI_MODELS_TO_TRY) if GEMINI_MODELS_TO_TRY else [GEMINI_MODEL]

    # Build tiered execution plan:
    # - When primary is Gemini: Gemini[0] -> Claude[0] -> Claude[1:] -> Gemini[1:]
    # - When primary is Claude: Claude[0] -> Gemini[0] -> Claude[1:] -> Gemini[1:]
    # Without failover: Primary (full list in one pass)
    stages: List[Tuple[str, Optional[List[str]]]] = []
    if can_failover:
        claude_models = _get_models_for_provider("claude")
        gemini_models = _get_models_for_provider("gemini")
        if active_prov == "gemini":
            if gemini_models:
                stages.append(("gemini", [gemini_models[0]]))
            if claude_models:
                stages.append(("claude", [claude_models[0]]))
            if len(claude_models) > 1:
                stages.append(("claude", claude_models[1:]))
            if len(gemini_models) > 1:
                stages.append(("gemini", gemini_models[1:]))
        else:
            if claude_models:
                stages.append(("claude", [claude_models[0]]))
            if gemini_models:
                stages.append(("gemini", [gemini_models[0]]))
            if len(claude_models) > 1:
                stages.append(("claude", claude_models[1:]))
            if len(gemini_models) > 1:
                stages.append(("gemini", gemini_models[1:]))
    else:
        stages.append((active_prov, None))

    result: Optional[QuestionResolution] = None
    prov_display = "Claude" if active_prov == "claude" else "Gemini"
    skip_provider: Dict[str, bool] = {"claude": False, "gemini": False}

    logger.info("Screen captured (%dx%d). Processing with %s...", image.width, image.height, prov_display)

    for idx, (stage_prov, stage_models) in enumerate(stages):
        if skip_provider.get(stage_prov, False):
            continue

        stage_display = "Claude" if stage_prov == "claude" else "Gemini"
        if idx > 0:
            model_preview = ", ".join(stage_models[:3]) if stage_models else "fallback"
            logger.warning("Failing over to %s (%s)...", stage_display, model_preview)

        try:
            stage_client = clients_by_provider.get(stage_prov)
            if stage_client is None:
                _, stage_client = get_active_client(stage_prov)
                clients_by_provider[stage_prov] = stage_client

            solve_kwargs: Dict[str, Any] = {
                "cursor_pos": cursor_pos,
                "provider": stage_prov,
            }
            if stage_models is not None:
                solve_kwargs["models"] = stage_models

            result = solve_question_from_image(stage_client, image, **solve_kwargs)
            prov_display = stage_display
            break
        except Exception as exc:
            logger.error("Failed to resolve question via %s API: %s", stage_display, exc)
            _, is_network = _classify_api_error(exc)
            if is_network:
                skip_provider[stage_prov] = True

    if result is None:
        flash_error_flutter()
        return

    logger.info(
        "%s response: question_found=%s, letter=%s, answer_index=%d, reasoning=%s",
        prov_display,
        result.question_found,
        result.winning_option_letter or "?",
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
    global CLAUDE_MODEL, MODEL_NAME, GEMINI_MODEL, AI_PROVIDER, API_TIMEOUT_SECONDS, ENABLE_PROVIDER_FAILOVER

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
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="API request timeout in seconds (default: 20.0).",
    )
    parser.add_argument(
        "--no-failover",
        action="store_true",
        help="Disable automatic cross-provider failover between Claude and Gemini.",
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
        if args.claude_model in CLAUDE_MODELS_TO_TRY:
            CLAUDE_MODELS_TO_TRY.remove(args.claude_model)
        CLAUDE_MODELS_TO_TRY.insert(0, args.claude_model)

    if args.gemini_model:
        MODEL_NAME = args.gemini_model
        GEMINI_MODEL = args.gemini_model
        for model_list in (GEMINI_MODELS_TO_TRY, MODELS_TO_TRY):
            if args.gemini_model in model_list:
                model_list.remove(args.gemini_model)
            model_list.insert(0, args.gemini_model)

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
            FLASH_OFF_DURATION = 0.22
            FLUTTER_DURATION = 0.06

    if args.no_clipboard:
        ENABLE_CLIPBOARD = False

    if args.timeout is not None:
        API_TIMEOUT_SECONDS = max(3.0, float(args.timeout))

    if args.no_failover:
        ENABLE_PROVIDER_FAILOVER = False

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

    # Initialize persistent warm primary & optional failover clients before printing banner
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
                "Questions will fail until an API key is provided, or switch to Gemini."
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

    secondary_provider = "gemini" if active_provider == "claude" else "claude"
    persistent_fallback_client: Optional[Any] = None
    if ENABLE_PROVIDER_FAILOVER and has_provider_credentials(secondary_provider):
        try:
            _, persistent_fallback_client = get_active_client(secondary_provider)
            logger.info("Persistent warm %s failover client initialized.", secondary_provider.upper())
        except Exception as exc:
            logger.debug("Could not pre-initialize %s failover client: %s", secondary_provider, exc)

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
            print(f" - Fallback models      : {', '.join(CLAUDE_MODELS_TO_TRY[1:4])}")
    else:
        print(f" - Primary model        : {MODEL_NAME}")
        if len(GEMINI_MODELS_TO_TRY) > 1:
            print(f" - Fallback models      : {', '.join(GEMINI_MODELS_TO_TRY[1:4])}")
    if ENABLE_PROVIDER_FAILOVER and has_provider_credentials(secondary_provider):
        if active_provider == "gemini":
            print(f" - Failover order       : {GEMINI_MODEL} -> {CLAUDE_MODEL} -> other Claude -> other Gemini")
        else:
            print(f" - Failover order       : {CLAUDE_MODEL} -> {GEMINI_MODEL} -> other Claude -> other Gemini")
    elif ENABLE_PROVIDER_FAILOVER:
        print(" - Cross-failover       : STANDBY (no secondary API key configured)")
    else:
        print(" - Cross-failover       : DISABLED")
    print(f" - API timeout          : {API_TIMEOUT_SECONDS:.0f}s")
    print(f" - Signaling LED        : {ACTIVE_SIGNAL_KEY['name']}")
    print(f" - Flash cadence        : {FLASH_SPEED_MODE.upper()} ({FLASH_ON_DURATION}s / {FLASH_OFF_DURATION}s)")
    print(f" - Clipboard sync       : {'ENABLED' if ENABLE_CLIPBOARD else 'DISABLED'}")
    print("=" * 60)
    print("-" * 60)
    print(">> Press [Enter] to hide this window (it will stay running silently).")
    print(f">> Press {HIDE_HOTKEY} at any time to unhide or re-hide.")
    print("-" * 60)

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
                    fallback_client=persistent_fallback_client,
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
