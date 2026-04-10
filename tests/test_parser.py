import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch, call

# Set required environment variables before importing the parser module
os.environ.setdefault('DDB_IMAGE_TABLE', 'test-image-table')
os.environ.setdefault('STATE_MACHINE_ARN', 'arn:aws:states:us-east-1:123456789:stateMachine:test')

# Mock aws_xray_sdk before import since the parser calls patch_all() at module level
mock_xray_module = MagicMock()
mock_xray_core = MagicMock()
mock_recorder = MagicMock()
# Make the xray_recorder.capture decorator a passthrough
mock_recorder.capture.return_value = lambda fn: fn
mock_xray_core.xray_recorder = mock_recorder
mock_xray_core.patch_all = MagicMock()

sys.modules['aws_xray_sdk'] = mock_xray_module
sys.modules['aws_xray_sdk.core'] = mock_xray_core

# Mock aws_embedded_metrics before import
mock_emf = MagicMock()


def mock_metric_scope(func):
    """Mock metric_scope decorator that injects a mock metrics object."""
    def wrapper(*args, **kwargs):
        mock_metrics = MagicMock()
        return func(*args, metrics=mock_metrics, **kwargs)
    return wrapper


mock_emf.metric_scope = mock_metric_scope
sys.modules['aws_embedded_metrics'] = mock_emf

# Mock boto3 resources/clients used at module level
mock_ddb_resource = MagicMock()
mock_ddb_table = MagicMock()
mock_ddb_resource.Table.return_value = mock_ddb_table
mock_sfn_client = MagicMock()

_original_boto3_client = None
_original_boto3_resource = None


def mock_boto3_client(service, **kwargs):
    if service == 'stepfunctions':
        return mock_sfn_client
    if service == 'rekognition':
        return MagicMock()
    return MagicMock()


def mock_boto3_resource(service, **kwargs):
    if service == 'dynamodb':
        return mock_ddb_resource
    return MagicMock()


import boto3
_original_boto3_client = boto3.client
_original_boto3_resource = boto3.resource
boto3.client = mock_boto3_client
boto3.resource = mock_boto3_resource

from lambdas.parser import index as parser

boto3.client = _original_boto3_client
boto3.resource = _original_boto3_resource


class TestParserHandler(unittest.TestCase):
    """Test the parser Lambda handler."""

    def setUp(self):
        mock_ddb_table.query.reset_mock()
        mock_ddb_table.put_item.reset_mock()
        mock_sfn_client.start_execution.reset_mock()

    @patch('lambdas.parser.index.boto3')
    def test_tweet_with_photo_is_processed(self, patched_boto3):
        """A tweet with a photo media that is not a duplicate gets processed."""
        mock_ddb_table.query.return_value = {'Items': [], 'Count': 0}
        mock_ddb_table.put_item.return_value = {}
        patched_boto3.client.return_value = mock_sfn_client
        mock_sfn_client.start_execution.return_value = {}

        event = [
            {
                'full_text': 'Hello selfie!',
                'extended_entities': {
                    'media': [
                        {
                            'type': 'photo',
                            'media_url_https': 'https://pbs.twimg.com/media/test.jpg',
                            'id_str': '12345'
                        }
                    ]
                }
            }
        ]

        mock_context = MagicMock()
        mock_context.aws_request_id = 'test-request-id'

        result = parser.handler(event, mock_context)

        self.assertTrue(result)
        mock_sfn_client.start_execution.assert_called_once()

    def test_tweet_without_extended_entities_is_skipped(self):
        """A tweet without extended_entities is skipped (no_image incremented)."""
        event = [
            {
                'full_text': 'No image here'
            }
        ]

        mock_context = MagicMock()
        mock_context.aws_request_id = 'test-request-id'

        result = parser.handler(event, mock_context)

        self.assertTrue(result)
        mock_sfn_client.start_execution.assert_not_called()

    def test_duplicate_image_is_skipped(self):
        """A tweet whose image already exists in DynamoDB is skipped."""
        mock_ddb_table.query.return_value = {
            'Items': [{'img_url': 'https://pbs.twimg.com/media/test.jpg'}],
            'Count': 1
        }

        event = [
            {
                'full_text': 'Duplicate selfie',
                'extended_entities': {
                    'media': [
                        {
                            'type': 'photo',
                            'media_url_https': 'https://pbs.twimg.com/media/test.jpg',
                            'id_str': '99999'
                        }
                    ]
                }
            }
        ]

        mock_context = MagicMock()
        mock_context.aws_request_id = 'test-request-id'

        result = parser.handler(event, mock_context)

        self.assertTrue(result)
        mock_sfn_client.start_execution.assert_not_called()

    def test_non_photo_media_is_skipped(self):
        """A tweet with non-photo media (e.g. video) is skipped."""
        event = [
            {
                'full_text': 'Video tweet',
                'extended_entities': {
                    'media': [
                        {
                            'type': 'video',
                            'media_url_https': 'https://pbs.twimg.com/media/vid.mp4',
                            'id_str': '88888'
                        }
                    ]
                }
            }
        ]

        mock_context = MagicMock()
        mock_context.aws_request_id = 'test-request-id'

        result = parser.handler(event, mock_context)

        self.assertTrue(result)
        mock_sfn_client.start_execution.assert_not_called()


if __name__ == '__main__':
    unittest.main()
