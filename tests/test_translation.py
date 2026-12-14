"""Run with python -m unittest discover -s tests from the repository root."""
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from backend.app import run_prediction
from backend.predictors import ReviewTooLong
from backend.translation import (
    TranslationTooLong, TranslationUnavailable, normalize_sentence, prepare_vietnamese,
)
from backend.vietnamese import is_vietnamese, restore_accents


class VietnameseReviews(unittest.TestCase):
    def test_detect(self):
        for text in ("Game này rất tệ.", "Game bị lag", "Tôi thích trò chơi này.", "Game hay"):
            self.assertTrue(is_vietnamese(text), text)
        for text in ("Game", "The café level is great!", "No lag at all.", "game " * 300):
            self.assertFalse(is_vietnamese(text), text)

    def test_gaming_term_and_missing_punctuation(self):
        self.assertEqual(normalize_sentence("game bị giật lag"), "Game chạy chậm vì lag.")
        self.assertEqual(normalize_sentence("không giật lag!"), "Không chạy chậm vì lag!")
        self.assertEqual(normalize_sentence("Có hay không?"), "Có hay không?")

    def test_unaccented_auto_detection(self):
        for text in ("Tai lai van khong mo duoc", "May chu bi loi", "Game ko hay",
                     "Ban cap nhat moi lam game muot hon", "Dieu khien qua kho"):
            with self.subTest(text=text):
                self.assertTrue(is_vietnamese(text))
        for text in ("My PC may crash", "Do I get a refund?", "I like this map",
                     "The combat is fun but the server has lag.", "The rat is cute!"):
            with self.subTest(text=text):
                self.assertFalse(is_vietnamese(text))

    def test_accents_preserve_context_and_boundaries(self):
        self.assertEqual(restore_accents("Dung mua, dung thu!"), "Đừng mua, dùng thử!")
        self.assertEqual(restore_accents("GTA V chay muot, do hoa dep."),
                         "GTA V chạy mượt, đồ họa đẹp.")
        self.assertEqual(restore_accents("Đồ họa đẹp nhưng may chu te"),
                         "Đồ họa đẹp nhưng máy chủ tệ")
        self.assertEqual(restore_accents("Ban cap nhat moi"), "Bản cập nhật mới")
        self.assertEqual(restore_accents("Bàn, bạn, bán."), "Bàn, bạn, bán.")

    def test_slang_after_restoration(self):
        self.assertEqual(normalize_sentence("toi da pha dao"), "Tôi đã hoàn thành trò chơi.")
        self.assertEqual(normalize_sentence("Game này không hút máu!"),
                         "Game này không ép người chơi trả tiền!")
        self.assertEqual(normalize_sentence("Combat da tay, nhung server te"),
                         "Chiến đấu rất thú vị, nhưng máy chủ tệ.")
        self.assertEqual(normalize_sentence("Debug trên PC"), "Debug trên PC.")
        self.assertEqual(prepare_vietnamese("Game ko hay.\nMay chu cham"),
                         "Game không hay.\nMáy chủ chậm.")

    @patch("backend.app.translate_to_english", return_value="I finished the game.")
    def test_api_translates_the_normalized_sentence(self, translate):
        result = run_prediction(self.predictor, "xgboost", "Toi da pha dao.")
        self.assertEqual(result.normalized_text, "Tôi đã hoàn thành trò chơi.")
        translate.assert_called_once_with(result.normalized_text)
        self.predictor.predict.assert_called_once_with("I finished the game.")

    def setUp(self):
        self.predictor = Mock()
        self.predictor.predict.return_value = {"mixed": 0.2, "negative": 0.7, "positive": 0.1}

    @patch("backend.app.translate_to_english", return_value="I don't like this game.")
    def test_prediction_uses_translation(self, translate):
        for model in ("roberta", "lstm", "xgboost"):
            response = run_prediction(self.predictor, model, "Tôi không thích trò chơi này.")
            self.assertEqual(response.source_language, "vi")
            self.assertEqual(response.translated_text, translate.return_value)
            self.predictor.predict.assert_called_with(translate.return_value)
        self.assertEqual(translate.call_count, 3)

    @patch("backend.app.translate_to_english", return_value="Great.")
    def test_override_and_english_passthrough(self, translate):
        for text, lang in (("I love it.", "auto"), ("Game này hay", "en")):
            result = run_prediction(self.predictor, "lstm", text, lang)
            self.assertIsNone(result.translated_text)
            self.assertIsNone(result.normalized_text)
            self.predictor.predict.assert_called_with(text)
        translate.assert_not_called()
        run_prediction(self.predictor, "lstm", "tuyet", "vi")
        translate.assert_called_once_with("Tuyệt.")

    @patch("backend.app.translate_to_english")
    def test_translation_failure_never_classifies_raw_text(self, translate):
        for error, status in ((TranslationUnavailable(), 503), (TranslationTooLong(513), 422)):
            translate.side_effect = error
            with self.assertRaises(HTTPException) as cm:
                run_prediction(self.predictor, "lstm", "Game này chán.")
            self.assertEqual(cm.exception.status_code, status)
        self.predictor.predict.assert_not_called()

    @patch("backend.app.translate_to_english", return_value="game " * 201)
    def test_english_limit_after_translation(self, translate):
        self.predictor.predict.side_effect = ReviewTooLong(201, 200)
        with self.assertRaises(HTTPException) as cm:
            run_prediction(self.predictor, "lstm", "Game này hay.")
        self.assertEqual(cm.exception.status_code, 422)
        self.assertTrue(cm.exception.detail["translated"])
        self.assertEqual(cm.exception.detail["tokens"], 201)
