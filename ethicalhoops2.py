"""
ethicalhoops2.py - Minimal-console-output variant of ethicalhoops.py.

Functions identically to ethicalhoops.py (same hotkeys, 4-tier AI failover,
clipboard sync, LED signaling, and system tray), except console output is
minimal:
    connecting...
    connected
    capture 1
    1 A
"""

import argparse
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import ethicalhoops
from dotenv import load_dotenv
from pynput import keyboard


def _suppress_console_logging() -> None:
    """Removes stderr StreamHandlers while preserving RotatingFileHandler logs to ethicalhoops.log."""
    for log_obj in (logging.getLogger(), ethicalhoops.logger):
        log_obj.handlers = [
            h for h in log_obj.handlers
            if not (isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler))
        ]


# Silence console log noise by default on import so cmd only shows minimal status/answers
_suppress_console_logging()
logger = ethicalhoops.logger


class CaptureCounter:
    """Thread-safe incrementing counter for capture numbers."""

    def __init__(self) -> None:
        self._value = 0
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:
            self._value += 1
            return self._value


def process_screen_and_signal(
    capture_num: int,
    client: Optional[Any] = None,
    active_window_only: bool = False,
    provider: Optional[str] = None,
    fallback_client: Optional[Any] = None,
) -> None:
    """Captures screen, resolves via 4-tier cascade, prints minimal result, copies letter, and flashes LED."""
    mode_name = "focused window" if active_window_only else "full screen"
    logger.info("Capture #%d activated (%s). Capturing...", capture_num, mode_name)
    print(f"capture {capture_num}", flush=True)

    cursor_pos = ethicalhoops.get_cursor_position()
    if cursor_pos:
        logger.debug("Mouse cursor detected at: X=%d, Y=%d", cursor_pos[0], cursor_pos[1])

    try:
        image = ethicalhoops.capture_screen(active_window_only=active_window_only)
    except Exception as exc:
        logger.error("Capture #%d screen capture failed: %s", capture_num, exc)
        print(f"{capture_num} ?", flush=True)
        ethicalhoops.flash_error_flutter()
        return

    active_prov = provider
    if client is not None and not active_prov:
        if (ethicalhoops.HAS_ANTHROPIC and isinstance(client, ethicalhoops.anthropic.Anthropic)) or (
            hasattr(client, "messages") and not hasattr(client, "models")
        ):
            active_prov = "claude"
        else:
            active_prov = "gemini"
    elif not active_prov:
        active_prov = ethicalhoops.determine_active_provider(provider)

    secondary_prov = "gemini" if active_prov == "claude" else "claude"
    can_failover = ethicalhoops.ENABLE_PROVIDER_FAILOVER and (
        fallback_client is not None or ethicalhoops.has_provider_credentials(secondary_prov)
    )

    clients_by_provider: Dict[str, Any] = {}
    if client is not None:
        clients_by_provider[active_prov] = client
    if fallback_client is not None:
        clients_by_provider[secondary_prov] = fallback_client

    def _get_models_for_provider(prov: str) -> List[str]:
        if prov == "claude":
            return list(ethicalhoops.CLAUDE_MODELS_TO_TRY) if ethicalhoops.CLAUDE_MODELS_TO_TRY else [ethicalhoops.CLAUDE_MODEL]
        return list(ethicalhoops.GEMINI_MODELS_TO_TRY) if ethicalhoops.GEMINI_MODELS_TO_TRY else [ethicalhoops.GEMINI_MODEL]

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

    result: Optional[ethicalhoops.QuestionResolution] = None
    prov_display = "Claude" if active_prov == "claude" else "Gemini"
    skip_provider: Dict[str, bool] = {"claude": False, "gemini": False}

    logger.info("Capture #%d screen (%dx%d). Processing with %s...", capture_num, image.width, image.height, prov_display)

    for idx, (stage_prov, stage_models) in enumerate(stages):
        if skip_provider.get(stage_prov, False):
            continue

        stage_display = "Claude" if stage_prov == "claude" else "Gemini"
        if idx > 0:
            model_preview = ", ".join(stage_models[:3]) if stage_models else "fallback"
            logger.warning("Capture #%d failing over to %s (%s)...", capture_num, stage_display, model_preview)

        try:
            stage_client = clients_by_provider.get(stage_prov)
            if stage_client is None:
                _, stage_client = ethicalhoops.get_active_client(stage_prov)
                clients_by_provider[stage_prov] = stage_client

            solve_kwargs: Dict[str, Any] = {
                "cursor_pos": cursor_pos,
                "provider": stage_prov,
            }
            if stage_models is not None:
                solve_kwargs["models"] = stage_models

            result = ethicalhoops.solve_question_from_image(stage_client, image, **solve_kwargs)
            prov_display = stage_display
            break
        except Exception as exc:
            logger.error("Capture #%d failed via %s API: %s", capture_num, stage_display, exc)
            _, is_network = ethicalhoops._classify_api_error(exc)
            if is_network:
                skip_provider[stage_prov] = True

    if result is None:
        print(f"{capture_num} ?", flush=True)
        ethicalhoops.flash_error_flutter()
        return

    logger.info(
        "Capture #%d %s response: question_found=%s, letter=%s, answer_index=%d, reasoning=%s",
        capture_num,
        prov_display,
        result.question_found,
        result.winning_option_letter or "?",
        result.answer_index,
        result.reasoning or "N/A",
    )

    if not result.question_found or result.answer_index < 1 or result.answer_index > 5:
        logger.warning("Capture #%d question not detected or answer index out of range (1-5).", capture_num)
        print(f"{capture_num} ?", flush=True)
        ethicalhoops.flash_error_flutter()
        return

    letter = chr(ord("A") + result.answer_index - 1)
    print(f"{capture_num} {letter}", flush=True)
    logger.info("Capture #%d Selected Option: %s (%d). Signalling via %s...", capture_num, letter, result.answer_index, ethicalhoops.ACTIVE_SIGNAL_KEY["name"])

    if ethicalhoops.ENABLE_CLIPBOARD:
        ethicalhoops.copy_answer_to_clipboard(result)

    ethicalhoops.flash_capslock(result.answer_index)


def _initialize_clients(active_provider: str) -> Tuple[Optional[Any], Optional[Any]]:
    """Initializes warm primary and optional failover clients and returns (primary_client, fallback_client)."""
    persistent_client: Optional[Any] = None
    if active_provider == "claude":
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                persistent_client = ethicalhoops.get_anthropic_client()
                logger.info("Persistent warm Anthropic Claude API client initialized (%s).", ethicalhoops.CLAUDE_MODEL)
            except Exception as exc:
                logger.warning("Could not initialize persistent Claude client: %s", exc)
    else:
        if os.getenv("GEMINI_API_KEY"):
            try:
                persistent_client = ethicalhoops.get_genai_client()
                logger.info("Persistent warm Gemini API client initialized (%s).", ethicalhoops.MODEL_NAME)
            except Exception as exc:
                logger.warning("Could not initialize persistent Gemini client: %s", exc)

    secondary_provider = "gemini" if active_provider == "claude" else "claude"
    persistent_fallback_client: Optional[Any] = None
    if ethicalhoops.ENABLE_PROVIDER_FAILOVER and ethicalhoops.has_provider_credentials(secondary_provider):
        try:
            _, persistent_fallback_client = ethicalhoops.get_active_client(secondary_provider)
            logger.info("Persistent warm %s failover client initialized.", secondary_provider.upper())
        except Exception as exc:
            logger.debug("Could not pre-initialize %s failover client: %s", secondary_provider, exc)

    return persistent_client, persistent_fallback_client


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EthicalHoops 2: Minimal-console silent screen question solver with hardware LED signaling."
    )
    parser.add_argument("--provider", choices=["auto", "claude", "gemini"])
    parser.add_argument("--claude-model")
    parser.add_argument("--gemini-model")
    parser.add_argument("--test-flash", type=int, nargs="?", const=3)
    parser.add_argument("--test-flutter", action="store_true")
    parser.add_argument("--test-screen", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--active-window", action="store_true")
    parser.add_argument("--hide", action="store_true")
    parser.add_argument("--auto-hide", type=float, metavar="SECONDS")
    parser.add_argument("--signal-key", choices=["caps", "scroll", "num"])
    parser.add_argument("--speed", choices=["fast", "normal"])
    parser.add_argument("--no-clipboard", action="store_true")
    parser.add_argument("--timeout", type=float, metavar="SECONDS")
    parser.add_argument("--no-failover", action="store_true")
    parser.add_argument("--no-tray", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()
    load_dotenv()

    if args.verbose and sys.stderr:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
        logging.getLogger().addHandler(stream_handler)
        logger.setLevel(logging.DEBUG)

    # CLI Overrides synced into ethicalhoops module globals
    if args.provider:
        ethicalhoops.AI_PROVIDER = args.provider

    if args.claude_model:
        ethicalhoops.CLAUDE_MODEL = args.claude_model
        if args.claude_model in ethicalhoops.CLAUDE_MODELS_TO_TRY:
            ethicalhoops.CLAUDE_MODELS_TO_TRY.remove(args.claude_model)
        ethicalhoops.CLAUDE_MODELS_TO_TRY.insert(0, args.claude_model)

    if args.gemini_model:
        ethicalhoops.MODEL_NAME = args.gemini_model
        ethicalhoops.GEMINI_MODEL = args.gemini_model
        for model_list in (ethicalhoops.GEMINI_MODELS_TO_TRY, ethicalhoops.MODELS_TO_TRY):
            if args.gemini_model in model_list:
                model_list.remove(args.gemini_model)
            model_list.insert(0, args.gemini_model)

    active_provider = ethicalhoops.determine_active_provider(args.provider)

    if args.signal_key:
        key_map = {"caps": "CAPS_LOCK", "scroll": "SCROLL_LOCK", "num": "NUM_LOCK"}
        ethicalhoops.ACTIVE_SIGNAL_KEY = ethicalhoops.SIGNAL_KEY_CONFIGS[key_map[args.signal_key]]

    if args.speed:
        if args.speed == "normal":
            ethicalhoops.FLASH_ON_DURATION = 0.25
            ethicalhoops.FLASH_OFF_DURATION = 0.35
            ethicalhoops.FLUTTER_DURATION = 0.08
        else:
            ethicalhoops.FLASH_ON_DURATION = 0.12
            ethicalhoops.FLASH_OFF_DURATION = 0.22
            ethicalhoops.FLUTTER_DURATION = 0.06

    if args.no_clipboard:
        ethicalhoops.ENABLE_CLIPBOARD = False

    if args.timeout is not None:
        ethicalhoops.API_TIMEOUT_SECONDS = max(3.0, float(args.timeout))

    if args.no_failover:
        ethicalhoops.ENABLE_PROVIDER_FAILOVER = False

    # Diagnostic modes
    if args.test_flash is not None:
        ethicalhoops.flash_signal_key(args.test_flash)
        return

    if args.test_flutter:
        ethicalhoops.flash_error_flutter()
        return

    if args.test_screen:
        img = ethicalhoops.capture_screen(active_window_only=args.active_window)
        print(f"{img.width}x{img.height}", flush=True)
        return

    counter = CaptureCounter()

    if args.once:
        print("connecting...", flush=True)
        persistent_client, persistent_fallback_client = _initialize_clients(active_provider)
        if persistent_client is not None or persistent_fallback_client is not None:
            print("connected", flush=True)
        else:
            print("connection failed", flush=True)
        process_screen_and_signal(
            capture_num=counter.next(),
            client=persistent_client,
            active_window_only=args.active_window,
            provider=active_provider,
            fallback_client=persistent_fallback_client,
        )
        return

    # Minimal startup output
    print("connecting...", flush=True)
    persistent_client, persistent_fallback_client = _initialize_clients(active_provider)
    if persistent_client is not None or persistent_fallback_client is not None:
        print("connected", flush=True)
    else:
        print("connection failed", flush=True)

    stop_event = threading.Event()

    def prompt_hide_worker() -> None:
        try:
            if args.hide:
                ethicalhoops.hide_console()
                return

            auto_hide_sec = args.auto_hide
            if auto_hide_sec is None and os.getenv("AUTO_HIDE_SECONDS"):
                try:
                    auto_hide_sec = float(os.getenv("AUTO_HIDE_SECONDS"))
                except ValueError:
                    auto_hide_sec = None

            if auto_hide_sec is not None and auto_hide_sec >= 0:
                if not stop_event.wait(auto_hide_sec):
                    ethicalhoops.hide_console()
                return

            if sys.stdin and sys.stdin.isatty():
                sys.stdin.readline()
                ethicalhoops.hide_console()
        except Exception:
            pass

    threading.Thread(target=prompt_hide_worker, daemon=True, name="HidePromptWorker").start()

    def run_worker_pipeline(active_window_only: bool = False) -> None:
        if not ethicalhoops.processing_lock.acquire(blocking=False):
            logger.warning("Trigger hotkey pressed, but a previous request is already in progress.")
            return

        capture_num = counter.next()

        def worker() -> None:
            try:
                process_screen_and_signal(
                    capture_num=capture_num,
                    client=persistent_client,
                    active_window_only=active_window_only,
                    provider=active_provider,
                    fallback_client=persistent_fallback_client,
                )
            except Exception as exc:
                logger.error("Unhandled exception in worker thread: %s", exc, exc_info=True)
                print(f"{capture_num} ?", flush=True)
                ethicalhoops.flash_error_flutter()
            finally:
                ethicalhoops.processing_lock.release()

        threading.Thread(target=worker, daemon=True, name="EthicalHoops2Worker").start()

    def on_full_screen_trigger() -> None:
        run_worker_pipeline(active_window_only=False)

    def on_window_trigger() -> None:
        run_worker_pipeline(active_window_only=True)

    def on_exit_pressed() -> None:
        logger.info("Exit hotkey pressed (%s). Terminating EthicalHoops2...", ethicalhoops.EXIT_HOTKEY)
        stop_event.set()
        if ethicalhoops._tray_icon:
            try:
                ethicalhoops._tray_icon.stop()
            except Exception:
                pass

    if ethicalhoops.ENABLE_TRAY and not args.no_tray:
        ethicalhoops.setup_system_tray(
            stop_event=stop_event,
            trigger_callback=run_worker_pipeline,
            client=persistent_client,
        )

    hotkey_bindings = {
        ethicalhoops.TRIGGER_HOTKEY: on_full_screen_trigger,
        ethicalhoops.TRIGGER_WINDOW_HOTKEY: on_window_trigger,
        ethicalhoops.EXIT_HOTKEY: on_exit_pressed,
        ethicalhoops.HIDE_HOTKEY: ethicalhoops.toggle_console,
    }

    try:
        with keyboard.GlobalHotKeys(hotkey_bindings) as hotkeys_listener:
            while not stop_event.is_set():
                time.sleep(0.2)
            hotkeys_listener.stop()
    except Exception as exc:
        logger.error("Failed to start global hotkey listener: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()

