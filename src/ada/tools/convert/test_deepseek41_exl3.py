"""Expert sampling for the DeepSeek V4.1 converter, without a model pack."""
import unittest

from deepseek41_exl3 import check_sample


class CheckSample(unittest.TestCase):
    def test_count_across_both_sources(self):
        for side, native, count in ((5, 5, 0), (5, 5, 1), (5, 5, 3), (1, 6, 6), (6, 1, 6), (0, 4, 3), (3, 0, 4), (0, 0, 1)):
            with self.subTest(side=side, native=native, count=count):
                exl3, ptq = list(range(side)), list(range(side, side + native))
                picks = check_sample(exl3, ptq, count)
                self.assertEqual(len(picks), min(count, side + native))
                self.assertEqual(len(set(picks)), len(picks))
                self.assertLessEqual(set(picks), set(exl3 + ptq))

    def test_balanced_and_repeatable(self):
        exl3, ptq = list(range(20)), list(range(20, 40))
        picks = check_sample(exl3, ptq, 24)
        self.assertEqual(picks, check_sample(exl3, ptq, 24))
        self.assertEqual(len(set(picks) & set(exl3)), 12)
        self.assertEqual(len(set(picks) & set(ptq)), 12)
