import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch, call

# Set required environment variables before importing the poller module
os.environ.setdefault('SEARCH_CHECKPOINT_TABLE_NAME', 'test-table')
os.environ.setdefault('SEARCH_TEXT', 'selfie')
os.environ.setdefault('TWEET_PROCESSOR_FUNCTION_NAME', 'test-parser')
os.environ.setdefault('BATCH_SIZE', '15')
os.environ.setdefault('SSM_PARAMETER_PREFIX', 'twitter-event-source')


# We need to mock tweepy and boto3 before importing the poller module,
# because module-level code runs _create_x_client() at import time.
mock_tweepy_module = MagicMock()
mock_tweepy_client_instance = MagicMock()
mock_tweepy_module.Client.return_value = mock_tweepy_client_instance

sys.modules['tweepy'] = mock_tweepy_module

# Mock boto3 resources/clients used at module level
mock_ssm_client = MagicMock()
mock_ssm_client.get_parameters.return_value = {
    'Parameters': [
        {'Name': '/twitter-event-source/consumer_key', 'Value': 'ck'},
        {'Name': '/twitter-event-source/consumer_secret', 'Value': 'cs'},
        {'Name': '/twitter-event-source/access_token', 'Value': 'at'},
        {'Name': '/twitter-event-source/access_token_secret', 'Value': 'ats'},
        {'Name': '/twitter-event-source/bearer_token', 'Value': 'bt'},
    ],
    'InvalidParameters': []
}

mock_lambda_client = MagicMock()
mock_ddb_resource = MagicMock()
mock_table = MagicMock()
mock_ddb_resource.Table.return_value = mock_table

_original_boto3_client = None
_original_boto3_resource = None


def mock_boto3_client(service, **kwargs):
    if service == 'ssm':
        return mock_ssm_client
    if service == 'lambda':
        return mock_lambda_client
    return MagicMock()


def mock_boto3_resource(service, **kwargs):
    if service == 'dynamodb':
        return mock_ddb_resource
    return MagicMock()


# Patch boto3 before importing poller
import boto3
_original_boto3_client = boto3.client
_original_boto3_resource = boto3.resource
boto3.client = mock_boto3_client
boto3.resource = mock_boto3_resource

# Now import the poller module
from lambdas.poller import index as poller

# Restore boto3 after import
boto3.client = _original_boto3_client
boto3.resource = _original_boto3_resource


class TestTransformToV1Format(unittest.TestCase):
    """Test _transform_to_v1_format correctly converts v2 responses."""

    def test_transform_with_media(self):
        """A v2 response with photo media produces correct v1.1 format."""
        v2_response = {
            'data': [
                {
                    'id': '12345',
                    'text': 'Hello selfie!',
                    'attachments': {'media_keys': ['media_key_1']}
                }
            ],
            'includes': {
                'media': [
                    {
                        'media_key': 'media_key_1',
                        'type': 'photo',
                        'url': 'https://pbs.twimg.com/media/test.jpg'
                    }
                ]
            },
            'meta': {
                'newest_id': '12345',
                'result_count': 1
            }
        }

        result = poller._transform_to_v1_format(v2_response)

        self.assertEqual(len(result), 1)
        tweet = result[0]
        self.assertEqual(tweet['full_text'], 'Hello selfie!')
        self.assertIn('extended_entities', tweet)
        media_list = tweet['extended_entities']['media']
        self.assertEqual(len(media_list), 1)
        self.assertEqual(media_list[0]['type'], 'photo')
        self.assertEqual(media_list[0]['media_url_https'], 'https://pbs.twimg.com/media/test.jpg')
        self.assertEqual(media_list[0]['id_str'], '12345')

    def test_transform_without_media(self):
        """A tweet with no media attachments has no extended_entities."""
        v2_response = {
            'data': [
                {
                    'id': '99999',
                    'text': 'No image here',
                }
            ],
            'includes': {},
            'meta': {
                'newest_id': '99999',
                'result_count': 1
            }
        }

        result = poller._transform_to_v1_format(v2_response)

        self.assertEqual(len(result), 1)
        tweet = result[0]
        self.assertEqual(tweet['full_text'], 'No image here')
        self.assertNotIn('extended_entities', tweet)

    def test_transform_empty_response(self):
        """An empty v2 response (no data key) returns an empty list."""
        result = poller._transform_to_v1_format({})
        self.assertEqual(result, [])

        result = poller._transform_to_v1_format({'data': []})
        self.assertEqual(result, [])

    def test_transform_multiple_media(self):
        """A tweet with multiple media items maps all of them."""
        v2_response = {
            'data': [
                {
                    'id': '55555',
                    'text': 'Multi photo',
                    'attachments': {'media_keys': ['mk1', 'mk2']}
                }
            ],
            'includes': {
                'media': [
                    {'media_key': 'mk1', 'type': 'photo', 'url': 'https://img1.jpg'},
                    {'media_key': 'mk2', 'type': 'video', 'url': 'https://vid1.mp4'},
                ]
            },
            'meta': {'newest_id': '55555', 'result_count': 1}
        }

        result = poller._transform_to_v1_format(v2_response)

        self.assertEqual(len(result), 1)
        media_list = result[0]['extended_entities']['media']
        self.assertEqual(len(media_list), 2)
        self.assertEqual(media_list[0]['type'], 'photo')
        self.assertEqual(media_list[1]['type'], 'video')

    def test_transform_uses_preview_image_url_fallback(self):
        """If url is missing, fall back to preview_image_url."""
        v2_response = {
            'data': [
                {
                    'id': '77777',
                    'text': 'Animated gif',
                    'attachments': {'media_keys': ['mk1']}
                }
            ],
            'includes': {
                'media': [
                    {'media_key': 'mk1', 'type': 'animated_gif', 'preview_image_url': 'https://preview.jpg'}
                ]
            },
            'meta': {'newest_id': '77777', 'result_count': 1}
        }

        result = poller._transform_to_v1_format(v2_response)

        media = result[0]['extended_entities']['media'][0]
        self.assertEqual(media['media_url_https'], 'https://preview.jpg')


class TestSearchBatches(unittest.TestCase):
    """Test _search_batches pagination logic."""

    def setUp(self):
        mock_table.get_item.return_value = {}

    def test_pagination_with_next_token(self):
        """Verify _search_batches follows next_token for pagination."""
        page1 = {
            'data': [
                {'id': '1', 'text': 'tweet1', 'attachments': {'media_keys': ['mk1']}}
            ],
            'includes': {
                'media': [{'media_key': 'mk1', 'type': 'photo', 'url': 'https://img1.jpg'}]
            },
            'meta': {'newest_id': '1', 'next_token': 'token_abc', 'result_count': 1}
        }
        page2 = {
            'data': [
                {'id': '2', 'text': 'tweet2', 'attachments': {'media_keys': ['mk2']}}
            ],
            'includes': {
                'media': [{'media_key': 'mk2', 'type': 'photo', 'url': 'https://img2.jpg'}]
            },
            'meta': {'newest_id': '2', 'result_count': 1}
        }

        mock_tweepy_client_instance.search_recent_tweets.side_effect = [page1, page2]
        mock_table.put_item.return_value = None

        batches = list(poller._search_batches())

        self.assertEqual(len(batches), 2)
        self.assertEqual(mock_tweepy_client_instance.search_recent_tweets.call_count, 2)
        # Second call should include next_token
        second_call_kwargs = mock_tweepy_client_instance.search_recent_tweets.call_args_list[1][1]
        self.assertEqual(second_call_kwargs.get('next_token'), 'token_abc')

    def test_no_results(self):
        """If the first search returns no data, yield nothing."""
        mock_tweepy_client_instance.search_recent_tweets.return_value = None

        batches = list(poller._search_batches())

        self.assertEqual(batches, [])

    def test_empty_data(self):
        """If the search returns a response with no data key, yield nothing."""
        mock_tweepy_client_instance.search_recent_tweets.return_value = {'meta': {'result_count': 0}}

        batches = list(poller._search_batches())

        self.assertEqual(batches, [])

    def tearDown(self):
        mock_tweepy_client_instance.search_recent_tweets.reset_mock()
        mock_tweepy_client_instance.search_recent_tweets.side_effect = None
        mock_table.get_item.reset_mock()
        mock_table.put_item.reset_mock()


class TestCreateXClient(unittest.TestCase):
    """Test that _create_x_client creates a tweepy.Client with correct params."""

    def test_client_created_with_bearer_token(self):
        """The tweepy.Client should be created with bearer_token from SSM."""
        # The module already called _create_x_client() at import time.
        # Verify that tweepy.Client was called with the bearer_token.
        mock_tweepy_module.Client.assert_called_once_with(
            bearer_token='bt',
            consumer_key='ck',
            consumer_secret='cs',
            access_token='at',
            access_token_secret='ats',
            return_type=dict,
            wait_on_rate_limit=True
        )


if __name__ == '__main__':
    unittest.main()
