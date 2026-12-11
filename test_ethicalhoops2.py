"""
Unit tests for ethicalhoops2.py
"""

import io
import logging
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from PIL import Image

import ethicalhoops
import ethicalhoops2


class TestEthicalHoops2(unittest.TestCase):

    def test_console_stream_handlers_suppressed(self):
        """Verify stderr StreamHandlers are removed while FileHandlers remain active."""
        root_handlers = logging.getLogger().handlers
        non_file_streams = [
            h for h in root_handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        ]
        file_handlers = [h for h in root_handlers if isinstance(h, logging.FileHandler)]
        self.assertEqual(len(non_file_streams), 0)
        self.assertGreaterEqual(len(file_handlers), 1)

    def test_capture_counter_increments_sequentially(self):
        """Verify CaptureCounter returns 1, 2, 3 sequentially."""
        counter = ethicalhoops2.CaptureCounter()
        self.assertEqual(counter.next(), 1)
        self.assertEqual(counter.next(), 2)
        self.assertEqual(counter.next(), 3)

    @patch("ethicalhoops.flash_capslock")
    @patch("ethicalhoops.copy_answer_to_clipboard")
    @patch("ethicalhoops.capture_screen")
    @patch("ethicalhoops.solve_question_from_image")
    def test_minimal_stdout_format_across_captures(
        self, mock_solve, mock_capture, mock_copy, mock_flash
    ):
        """Verify stdout prints only 'capture N' and 'N <LETTER>' across consecutive captures."""
        mock_capture.return_value = Image.new("RGB", (100, 100), color="white")
        mock_solve.side_effect = [
            ethicalhoops.QuestionResolution(question_found=True, answer_index=1, winning_option_letter="A"),
            ethicalhoops.QuestionResolution(question_found=True, answer_index=3, winning_option_letter="C"),
        ]

        buf = io.StringIO()
        client = MagicMock()
        with redirect_stdout(buf):
            ethicalhoops2.process_screen_and_signal(capture_num=1, client=client, provider="claude")
            ethicalhoops2.process_screen_and_signal(capture_num=2, client=client, provider="claude")

        self.assertEqual(buf.getvalue().splitlines(), ["capture 1", "1 A", "capture 2", "2 C"])
        self.assertEqual(mock_flash.call_count, 2)

    @patch("ethicalhoops.flash_error_flutter")
    @patch("ethicalhoops.capture_screen")
    @patch("ethicalhoops.solve_question_from_image")
    def test_no_question_prints_question_mark(self, mock_solve, mock_capture, mock_flutter):
        """Verify missing question prints 'N ?' and triggers error flutter."""
        mock_capture.return_value = Image.new("RGB", (100, 100), color="white")
        mock_solve.return_value = ethicalhoops.QuestionResolution(question_found=False, answer_index=0)

        buf = io.StringIO()
        with redirect_stdout(buf):
            ethicalhoops2.process_screen_and_signal(capture_num=1, client=MagicMock(), provider="claude")

        self.assertEqual(buf.getvalue().splitlines(), ["capture 1", "1 ?"])
        mock_flutter.assert_called_once()

    @patch("ethicalhoops2.keyboard.GlobalHotKeys")
    @patch("ethicalhoops2._initialize_clients")
    def test_main_prints_connecting_then_connected(self, mock_init_clients, mock_hotkeys):
        """Verify startup prints 'connecting...' followed by 'connected' and nothing else."""
        mock_init_clients.return_value = (MagicMock(), MagicMock())
        mock_cm = MagicMock()
        mock_hotkeys.return_value = mock_cm
        # Exit immediately after GlobalHotKeys enters
        mock_cm.__enter__.side_effect = KeyboardInterrupt()

        buf = io.StringIO()
        with patch("sys.argv", ["ethicalhoops2.py", "--no-tray"]):
            with redirect_stdout(buf):
                try:
                    ethicalhoops2.main()
                except KeyboardInterrupt:
                    pass

        self.assertEqual(buf.getvalue().splitlines(), ["connecting...", "connected"])


if __name__ == "__main__":
    unittest.main()

