# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
import json
import sys
import os
import unittest
from unittest.mock import patch, MagicMock, PropertyMock
from io import BytesIO
from botocore.exceptions import ClientError


def _make_bedrock_response(text):
    """Helper to create a mock Bedrock invoke_model response."""
    body_content = json.dumps({
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn"
    }).encode('utf-8')
    mock_body = BytesIO(body_content)
    return {"body": mock_body}


def _make_client_error(error_code, message="test error"):
    """Helper to create a botocore ClientError."""
    return ClientError(
        {"Error": {"Code": error_code, "Message": message}},
        "InvokeModel"
    )


# Patch boto3.client and heavy imports before importing the module under test
_mock_boto3_clients = {}

def _mock_boto3_client(service_name, **kwargs):
    if service_name not in _mock_boto3_clients:
        _mock_boto3_clients[service_name] = MagicMock()
    return _mock_boto3_clients[service_name]


# We need to mock several module-level dependencies before importing index
# PIL.Image, aws_xray_sdk, aws_embedded_metrics are imported at module level
_mock_image_module = MagicMock()
_mock_xray_module = MagicMock()
_mock_xray_core_module = MagicMock()
_mock_emf_module = MagicMock()

# The metric_scope decorator should just pass through
def _fake_metric_scope(func):
    def wrapper(event, context):
        metrics = MagicMock()
        return func(event, context, metrics)
    return wrapper

_mock_emf_module.metric_scope = _fake_metric_scope

sys.modules['PIL'] = MagicMock()
sys.modules['PIL.Image'] = _mock_image_module
sys.modules['aws_xray_sdk'] = _mock_xray_module
sys.modules['aws_xray_sdk.core'] = _mock_xray_core_module
sys.modules['aws_embedded_metrics'] = _mock_emf_module

with patch('boto3.client', side_effect=_mock_boto3_client):
    from lambdas.processFaces import index


class TestGetDominantLanguage(unittest.TestCase):

    def setUp(self):
        self.mock_bedrock = MagicMock()
        self._orig_bedrock = index.bedrock
        index.bedrock = self.mock_bedrock

    def tearDown(self):
        index.bedrock = self._orig_bedrock

    def test_get_dominant_language_success(self):
        """Successful Bedrock call returns detected language code."""
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("es")
        result = index.GetDominantLanguage("This is a long enough text for language detection testing")
        self.assertEqual(result, "es")
        self.mock_bedrock.invoke_model.assert_called_once()

    def test_get_dominant_language_short_text(self):
        """Text <= 25 chars returns default 'en' without calling Bedrock."""
        result = index.GetDominantLanguage("Short text")
        self.assertEqual(result, "en")
        self.mock_bedrock.invoke_model.assert_not_called()

    def test_get_dominant_language_exactly_25_chars(self):
        """Text with exactly 25 chars returns default 'en' without calling Bedrock."""
        text = "a" * 25
        result = index.GetDominantLanguage(text)
        self.assertEqual(result, "en")
        self.mock_bedrock.invoke_model.assert_not_called()

    @patch('lambdas.processFaces.index.sleep')
    def test_get_dominant_language_error_fallback(self, mock_sleep):
        """Transient errors trigger retries and eventually return default 'en'."""
        self.mock_bedrock.invoke_model.side_effect = _make_client_error("ThrottlingException")
        result = index.GetDominantLanguage("This is a long enough text for language detection testing")
        self.assertEqual(result, "en")
        self.assertEqual(self.mock_bedrock.invoke_model.call_count, 5)

    @patch('lambdas.processFaces.index.sleep')
    def test_get_dominant_language_no_retry_on_validation_error(self, mock_sleep):
        """ValidationException does not trigger retries."""
        self.mock_bedrock.invoke_model.side_effect = _make_client_error("ValidationException")
        result = index.GetDominantLanguage("This is a long enough text for language detection testing")
        self.assertEqual(result, "en")
        self.assertEqual(self.mock_bedrock.invoke_model.call_count, 1)

    @patch('lambdas.processFaces.index.sleep')
    def test_get_dominant_language_retry_then_success(self, mock_sleep):
        """Transient error followed by success returns detected language."""
        self.mock_bedrock.invoke_model.side_effect = [
            _make_client_error("ThrottlingException"),
            _make_client_error("ServiceUnavailableException"),
            _make_bedrock_response("fr")
        ]
        result = index.GetDominantLanguage("This is a long enough text for language detection testing")
        self.assertEqual(result, "fr")
        self.assertEqual(self.mock_bedrock.invoke_model.call_count, 3)


class TestGetSentiment(unittest.TestCase):

    def setUp(self):
        self.mock_bedrock = MagicMock()
        self._orig_bedrock = index.bedrock
        index.bedrock = self.mock_bedrock

    def tearDown(self):
        index.bedrock = self._orig_bedrock

    def test_get_sentiment_positive(self):
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("POSITIVE")
        result = index.GetSentiment("I love this amazing day!", "en")
        self.assertEqual(result, "POSITIVE")

    def test_get_sentiment_negative(self):
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("NEGATIVE")
        result = index.GetSentiment("This is terrible and awful.", "en")
        self.assertEqual(result, "NEGATIVE")

    def test_get_sentiment_neutral(self):
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("NEUTRAL")
        result = index.GetSentiment("The weather report is available.", "en")
        self.assertEqual(result, "NEUTRAL")

    def test_get_sentiment_mixed(self):
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("MIXED")
        result = index.GetSentiment("Good food but bad service.", "en")
        self.assertEqual(result, "MIXED")

    def test_get_sentiment_invalid_response(self):
        """Invalid sentiment label from model should default to NEUTRAL."""
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("HAPPY")
        result = index.GetSentiment("This is a test.", "en")
        self.assertEqual(result, "NEUTRAL")

    def test_get_sentiment_whitespace_handling(self):
        """Response with extra whitespace should be handled correctly."""
        self.mock_bedrock.invoke_model.return_value = _make_bedrock_response("  positive  ")
        result = index.GetSentiment("I love this!", "en")
        self.assertEqual(result, "POSITIVE")

    @patch('lambdas.processFaces.index.sleep')
    def test_get_sentiment_error_fallback(self, mock_sleep):
        """Transient errors trigger retries and eventually return NEUTRAL."""
        self.mock_bedrock.invoke_model.side_effect = _make_client_error("ThrottlingException")
        result = index.GetSentiment("Testing error handling.", "en")
        self.assertEqual(result, "NEUTRAL")
        self.assertEqual(self.mock_bedrock.invoke_model.call_count, 5)

    @patch('lambdas.processFaces.index.sleep')
    def test_get_sentiment_no_retry_on_validation_error(self, mock_sleep):
        """ValidationException does not trigger retries."""
        self.mock_bedrock.invoke_model.side_effect = _make_client_error("ValidationException")
        result = index.GetSentiment("Testing validation error.", "en")
        self.assertEqual(result, "NEUTRAL")
        self.assertEqual(self.mock_bedrock.invoke_model.call_count, 1)


class TestHandler(unittest.TestCase):

    def setUp(self):
        self.mock_bedrock = MagicMock()
        self.mock_s3 = MagicMock()
        self.mock_firehose = MagicMock()
        self._orig_bedrock = index.bedrock
        self._orig_s3 = index.s3
        self._orig_firehose = index.firehose
        self._orig_bucket = index.BUCKET_NAME
        self._orig_firehose_name = index.FireHoseName
        index.bedrock = self.mock_bedrock
        index.s3 = self.mock_s3
        index.firehose = self.mock_firehose
        index.BUCKET_NAME = "test-bucket"
        index.FireHoseName = "test-stream"

    def tearDown(self):
        index.bedrock = self._orig_bedrock
        index.s3 = self._orig_s3
        index.firehose = self._orig_firehose
        index.BUCKET_NAME = self._orig_bucket
        index.FireHoseName = self._orig_firehose_name

    @patch('lambdas.processFaces.index.Image')
    @patch('lambdas.processFaces.index.requests')
    @patch('lambdas.processFaces.index.xray_recorder')
    def test_handler_assigns_sentiment(self, mock_xray, mock_requests, mock_image):
        """Handler correctly assigns sentiment from Bedrock to face data."""
        # Mock Bedrock responses: first for language, then for sentiment
        self.mock_bedrock.invoke_model.side_effect = [
            _make_bedrock_response("en"),
            _make_bedrock_response("POSITIVE")
        ]

        # Mock image download and PIL
        mock_response = MagicMock()
        mock_response.content = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        mock_requests.get.return_value = mock_response

        mock_img = MagicMock()
        mock_img.size = (800, 600)
        mock_image.open.return_value = mock_img

        face_data = {
            "image_url": "https://example.com/image.jpg",
            "full_text": "This is a wonderful selfie with friends on a beautiful day!",
            "tweet_id": "12345",
            "facerecords": [
                {
                    "Confidence": 99.5,
                    "Gender": {"Value": "Male", "Confidence": 99.0},
                    "Emotions": [{"Type": "HAPPY", "Confidence": 95.0}],
                    "AgeRange": {"Low": 25, "High": 35},
                    "BoundingBox": {
                        "Left": 0.1,
                        "Top": 0.2,
                        "Width": 0.3,
                        "Height": 0.4
                    }
                }
            ]
        }

        event = {"data": json.dumps(face_data)}
        context = MagicMock()
        context.aws_request_id = "test-request-id"

        result = index.handler(event, context)

        self.assertEqual(result['result'], 'Succeed')
        self.assertEqual(result['count'], '1')

        # Verify S3 was called and sentiment is in the data
        self.mock_s3.put_object.assert_called_once()
        s3_call_args = self.mock_s3.put_object.call_args
        s3_body = json.loads(s3_call_args[1]['Body'] if 'Body' in s3_call_args[1] else s3_call_args.kwargs['Body'])
        self.assertIn(s3_body['sentiment'], ['POSITIVE', 'NEGATIVE', 'NEUTRAL', 'MIXED'])
        self.assertEqual(s3_body['sentiment'], 'POSITIVE')

        # Verify Firehose was called
        self.mock_firehose.put_record.assert_called_once()

    @patch('lambdas.processFaces.index.xray_recorder')
    def test_handler_moderated_event(self, mock_xray):
        """Handler returns Moderated for moderated events."""
        event = {"result": "Moderated", "msg": "Content moderated"}
        context = MagicMock()

        result = index.handler(event, context)
        self.assertEqual(result['result'], 'Moderated')


if __name__ == '__main__':
    unittest.main()
