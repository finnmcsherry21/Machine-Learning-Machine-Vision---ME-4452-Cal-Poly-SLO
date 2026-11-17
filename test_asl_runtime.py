"""Fast, hardware-free regression tests for ASL runtime logic."""

import unittest

from asl_runtime import RecognitionController


class RecognitionControllerTests(unittest.TestCase):
    def new_controller(self):
        return RecognitionController(hold_seconds=0.5, nothing_reset_seconds=0.3, minimum_confidence=0.8)

    def test_stable_sign_is_accepted_once_then_locks(self):
        controller = self.new_controller()
        self.assertIsNone(controller.observe("A", 0.99, 0.0).accepted_label)
        event = controller.observe("A", 0.99, 0.5)
        self.assertEqual(event.accepted_label, "A")
        self.assertEqual(controller.text, "A")
        self.assertFalse(controller.armed)
        self.assertIsNone(controller.observe("A", 0.99, 2.0).accepted_label)
        self.assertEqual(controller.text, "A")

    def test_requires_verified_nothing_before_repeated_letter(self):
        controller = self.new_controller()
        controller.observe("A", 0.99, 0.0)
        controller.observe("A", 0.99, 0.5)
        controller.observe("nothing", 0.99, 0.6)
        self.assertFalse(controller.armed)
        controller.observe("nothing", 0.99, 0.9)
        self.assertTrue(controller.armed)
        controller.observe("A", 0.99, 1.0)
        controller.observe("A", 0.99, 1.5)
        self.assertEqual(controller.text, "AA")

    def test_noise_low_confidence_and_changes_restart_hold_timer(self):
        controller = self.new_controller()
        controller.observe("B", 0.99, 0.0)
        controller.observe("C", 0.99, 0.4)
        self.assertIsNone(controller.observe("C", 0.99, 0.5).accepted_label)
        controller.observe("C", 0.50, 0.6)
        self.assertIsNone(controller.observe("C", 0.99, 1.0).accepted_label)
        self.assertEqual(controller.observe("C", 0.99, 1.5).accepted_label, "C")

    def test_space_delete_empty_and_uncertain_nothing(self):
        controller = self.new_controller()
        controller.observe("del", 0.99, 0.0)
        event = controller.observe("del", 0.99, 0.5)
        self.assertEqual(event.accepted_label, "del")
        self.assertEqual(controller.text, "")
        controller.observe("nothing", 0.50, 0.7)
        self.assertFalse(controller.armed)
        controller.observe("nothing", 0.99, 1.0)
        controller.observe("nothing", 0.99, 1.3)
        controller.observe("space", 0.99, 1.4)
        controller.observe("space", 0.99, 1.9)
        self.assertEqual(controller.text, " ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
