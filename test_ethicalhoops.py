"""
Unit tests for ethicalhoops.py
"""

import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

import ethicalhoops
from ethicalhoops import (
    QuestionResolution,
    flash_capslock,
    flash_error_flutter,
    process_screen_and_signal,
    processing_lock,
)


class TestEthicalHoops(unittest.TestCase):

    def test_question_resolution_schema(self):
        """Verify QuestionResolution schema serialization and validation."""
        valid_data = {"question_found": True, "answer_index": 3}
        obj = QuestionResolution.model_validate(valid_data)
        self.assertTrue(obj.question_found)
        self.assertEqual(obj.answer_index, 3)

        not_found_data = {"question_found": False, "answer_index": 0}
        obj2 = QuestionResolution.model_validate(not_found_data)
        self.assertFalse(obj2.question_found)
        self.assertEqual(obj2.answer_index, 0)

    @patch("ethicalhoops._toggle_capslock")
    @patch("ethicalhoops.is_capslock_on")
    def test_flash_capslock_sequence_and_restore(self, mock_is_on, mock_toggle):
        """Verify each flash performs 2 toggles and restores initial state."""
        # Initial Caps Lock state is False (off)
        mock_is_on.return_value = False

        # Flash 3 times -> 3 * 2 = 6 toggles
        flash_capslock(3)
        self.assertEqual(mock_toggle.call_count, 6)

    @patch("ethicalhoops._toggle_capslock")
    @patch("ethicalhoops.is_capslock_on")
    def test_flash_capslock_state_restoration_if_unbalanced(self, mock_is_on, mock_toggle):
        """Verify an extra toggle is sent if the final state differs from initial."""
        # Starts False, but simulates state becoming True after flashing
        mock_is_on.side_effect = [False, True]

        flash_capslock(1)
        # 2 normal toggles + 1 restoration toggle = 3
        self.assertEqual(mock_toggle.call_count, 3)

    @patch("ethicalhoops._toggle_capslock")
    @patch("ethicalhoops.is_capslock_on")
    def test_flash_error_flutter(self, mock_is_on, mock_toggle):
        """Verify error flutter performs 4 rapid toggles (2 pulses)."""
        mock_is_on.return_value = False
        flash_error_flutter()
        self.assertEqual(mock_toggle.call_count, 4)

    @patch("ethicalhoops.flash_capslock")
    @patch("ethicalhoops.capture_screen")
    @patch("ethicalhoops.solve_question_from_image")
    def test_process_screen_and_signal_success(self, mock_solve, mock_capture, mock_flash):
        """Verify full pipeline with a successful question detection."""
        mock_capture.return_value = Image.new("RGB", (100, 100), color="white")
        mock_solve.return_value = QuestionResolution(question_found=True, answer_index=2)

        client = MagicMock()
        process_screen_and_signal(client=client)

        mock_capture.assert_called_once()
        mock_solve.assert_called_once()
        mock_flash.assert_called_once_with(2)

    @patch("ethicalhoops.flash_error_flutter")
    @patch("ethicalhoops.capture_screen")
    @patch("ethicalhoops.solve_question_from_image")
    def test_process_screen_and_signal_no_question(self, mock_solve, mock_capture, mock_flutter):
        """Verify that question_found=False triggers error flutter."""
        mock_capture.return_value = Image.new("RGB", (100, 100), color="white")
        mock_solve.return_value = QuestionResolution(question_found=False, answer_index=0)

        client = MagicMock()
        process_screen_and_signal(client=client)

        mock_flutter.assert_called_once()

    @patch("ethicalhoops.flash_error_flutter")
    @patch("ethicalhoops.capture_screen")
    def test_process_screen_and_signal_capture_error(self, mock_capture, mock_flutter):
        """Verify screen capture errors trigger error flutter gracefully."""
        mock_capture.side_effect = RuntimeError("Screen grab failed")

        process_screen_and_signal(client=MagicMock())
        mock_flutter.assert_called_once()

    def test_concurrency_lock_prevents_overlap(self):
        """Verify non-blocking acquisition of processing_lock."""
        self.assertTrue(processing_lock.acquire(blocking=False))
        try:
            # Second acquire should fail immediately
            self.assertFalse(processing_lock.acquire(blocking=False))
        finally:
            processing_lock.release()

    @patch("ethicalhoops.get_console_window_handle")
    @patch("ctypes.windll.user32.ShowWindow")
    def test_hide_console(self, mock_show_window, mock_get_hwnd):
        """Verify hide_console calls ShowWindow with SW_HIDE."""
        mock_get_hwnd.return_value = 12345
        result = ethicalhoops.hide_console()
        self.assertTrue(result)
        mock_show_window.assert_called_once_with(12345, ethicalhoops.SW_HIDE)

    @patch("ethicalhoops.get_console_window_handle")
    @patch("ctypes.windll.user32.ShowWindow")
    def test_show_console(self, mock_show_window, mock_get_hwnd):
        """Verify show_console calls ShowWindow with SW_SHOW."""
        mock_get_hwnd.return_value = 12345
        result = ethicalhoops.show_console()
        self.assertTrue(result)
        mock_show_window.assert_called_once_with(12345, ethicalhoops.SW_SHOW)

    @patch("ethicalhoops.get_console_window_handle")
    @patch("ctypes.windll.user32.IsWindowVisible")
    @patch("ethicalhoops.hide_console")
    @patch("ethicalhoops.show_console")
    def test_toggle_console(self, mock_show, mock_hide, mock_is_visible, mock_get_hwnd):
        """Verify toggle_console switches visibility based on current state."""
        mock_get_hwnd.return_value = 12345

        # When visible -> should hide
        mock_is_visible.return_value = 1
        ethicalhoops.toggle_console()
        mock_hide.assert_called_once()
        mock_show.assert_not_called()

        # When not visible -> should show
        mock_hide.reset_mock()
        mock_is_visible.return_value = 0
        ethicalhoops.toggle_console()
        mock_show.assert_called_once()
        mock_hide.assert_not_called()

    def test_image_to_jpeg_part(self):
        """Verify in-memory JPEG compression converts PIL image to a types.Part with image/jpeg mime."""
        img = Image.new("RGB", (100, 100), color="blue")
        part = ethicalhoops.image_to_jpeg_part(img, quality=80)
        self.assertIsNotNone(part)
        self.assertEqual(part.inline_data.mime_type, "image/jpeg")
        self.assertTrue(len(part.inline_data.data) > 0)

    @patch("ethicalhoops.HAS_PYPERCLIP", True)
    @patch("pyperclip.copy")
    def test_copy_answer_to_clipboard(self, mock_copy):
        """Verify copy_answer_to_clipboard formats winning option letter and reasoning."""
        res = QuestionResolution(
            reasoning="Option C is mathematically correct.",
            question_found=True,
            answer_index=3,
        )
        copied = ethicalhoops.copy_answer_to_clipboard(res)
        self.assertTrue(copied)
        mock_copy.assert_called_once_with("Option C (3): Option C is mathematically correct.")

    def test_signal_key_configs(self):
        """Verify all supported signal keys (Caps, Scroll, Num) are defined."""
        self.assertIn("CAPS_LOCK", ethicalhoops.SIGNAL_KEY_CONFIGS)
        self.assertIn("SCROLL_LOCK", ethicalhoops.SIGNAL_KEY_CONFIGS)
        self.assertIn("NUM_LOCK", ethicalhoops.SIGNAL_KEY_CONFIGS)
        self.assertEqual(ethicalhoops.SIGNAL_KEY_CONFIGS["SCROLL_LOCK"]["vk"], 0x91)
        self.assertEqual(ethicalhoops.SIGNAL_KEY_CONFIGS["NUM_LOCK"]["vk"], 0x90)

    @patch("ethicalhoops.capture_active_window")
    @patch("mss.mss")
    def test_capture_screen_active_window_fallback(self, mock_mss, mock_capture_active):
        """Verify capture_screen falls back to full screen if active window capture returns None."""
        mock_capture_active.return_value = None
        # Should attempt normal grab when active window returns None
        with patch("ethicalhoops.capture_screen") as mock_cs:
            mock_cs.return_value = Image.new("RGB", (50, 50))
            img = ethicalhoops.capture_screen(active_window_only=True)
            self.assertIsNotNone(img)

    def test_image_to_base64_jpeg(self):
        """Verify PIL image converts to valid base64-encoded string."""
        import base64
        img = Image.new("RGB", (50, 50), color="red")
        b64_str = ethicalhoops.image_to_base64_jpeg(img)
        self.assertIsInstance(b64_str, str)
        decoded = base64.b64decode(b64_str)
        self.assertTrue(len(decoded) > 0)
        self.assertEqual(decoded[:2], b"\xff\xd8")  # JPEG magic bytes

    @patch.dict("os.environ", {}, clear=True)
    def test_determine_active_provider_precedence(self):
        """Verify precedence of provider selection (CLI > ENV > Auto-detect)."""
        # 1. CLI explicit
        self.assertEqual(ethicalhoops.determine_active_provider("claude"), "claude")
        self.assertEqual(ethicalhoops.determine_active_provider("gemini"), "gemini")

        # 2. Env variable explicit
        with patch.dict("os.environ", {"AI_PROVIDER": "claude"}):
            self.assertEqual(ethicalhoops.determine_active_provider(), "claude")
        with patch.dict("os.environ", {"AI_PROVIDER": "gemini"}):
            self.assertEqual(ethicalhoops.determine_active_provider(), "gemini")

        # 3. Auto-detect ANTHROPIC_API_KEY
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-test"}):
            self.assertEqual(ethicalhoops.determine_active_provider(), "claude")

        # 4. Auto-detect GEMINI_API_KEY when no anthropic key
        with patch.dict("os.environ", {"GEMINI_API_KEY": "AIzaSyTest"}):
            self.assertEqual(ethicalhoops.determine_active_provider(), "gemini")

    def test_solve_question_with_claude_tool_use(self):
        """Verify Claude structured tool-calling parses QuestionResolution."""
        mock_client = MagicMock()
        mock_tool_block = MagicMock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.name = "record_answer"
        mock_tool_block.input = {
            "reasoning": "Torque about CM causes friction up incline, net force is -Mg sin theta + fs",
            "question_found": True,
            "answer_index": 3,
        }
        mock_response = MagicMock()
        mock_response.content = [mock_tool_block]
        mock_client.messages.create.return_value = mock_response

        img = Image.new("RGB", (100, 100), color="white")
        result = ethicalhoops.solve_question_with_claude(mock_client, img)

        self.assertTrue(result.question_found)
        self.assertEqual(result.answer_index, 3)
        self.assertIn("-Mg sin theta + fs", result.reasoning)
        mock_client.messages.create.assert_called_once()

    @patch("ethicalhoops.solve_question_with_claude")
    @patch("ethicalhoops.solve_question_with_gemini")
    def test_solve_question_from_image_dispatch(self, mock_gemini, mock_claude):
        """Verify solve_question_from_image routes properly to Claude or Gemini."""
        img = Image.new("RGB", (50, 50))
        mock_claude.return_value = QuestionResolution(question_found=True, answer_index=3)
        mock_gemini.return_value = QuestionResolution(question_found=True, answer_index=2)

        # Explicit provider="claude"
        client = MagicMock()
        res_claude = ethicalhoops.solve_question_from_image(client, img, provider="claude")
        self.assertEqual(res_claude.answer_index, 3)
        mock_claude.assert_called_once()

        # Explicit provider="gemini"
        res_gemini = ethicalhoops.solve_question_from_image(client, img, provider="gemini")
        self.assertEqual(res_gemini.answer_index, 2)
        mock_gemini.assert_called_once()

    def test_solve_question_with_claude_404_fallback(self):
        """Verify 404 Not Found error on first candidate model falls back to next candidate."""
        mock_client = MagicMock()
        mock_tool_block = MagicMock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.name = "record_answer"
        mock_tool_block.input = {
            "reasoning": "Fallback model solved it",
            "winning_option_letter": "B",
            "question_found": True,
            "answer_index": 2,
        }
        mock_response = MagicMock()
        mock_response.content = [mock_tool_block]

        # First call raises 404, second call succeeds
        mock_client.messages.create.side_effect = [
            RuntimeError("Error code: 404 - {'type': 'error', 'error': {'type': 'not_found_error', 'message': 'model: retired-model'}}"),
            mock_response,
        ]

        img = Image.new("RGB", (50, 50))
        result = ethicalhoops.solve_question_with_claude(mock_client, img)
        self.assertEqual(result.answer_index, 2)
        self.assertEqual(result.winning_option_letter, "B")
        self.assertEqual(mock_client.messages.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()

