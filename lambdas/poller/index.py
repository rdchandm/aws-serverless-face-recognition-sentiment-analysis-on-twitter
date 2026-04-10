import json
import os
import sys

import boto3
import tweepy

from boto3.dynamodb.conditions import Attr, Or
from botocore.exceptions import ClientError

LAMBDA = boto3.client('lambda')
SSM = boto3.client('ssm')
DDB = boto3.resource('dynamodb')
TABLE = DDB.Table(os.getenv('SEARCH_CHECKPOINT_TABLE_NAME'))
RECORD_KEY = 'checkpoint'

SEARCH_TEXT = os.getenv('SEARCH_TEXT')
TWEET_PROCESSOR_FUNCTION_NAME = os.getenv('TWEET_PROCESSOR_FUNCTION_NAME')
BATCH_SIZE = int(os.getenv('BATCH_SIZE'))

SSM_PARAMETER_PREFIX = os.getenv("SSM_PARAMETER_PREFIX")
CONSUMER_KEY_PARAM_NAME = '/{}/consumer_key'.format(SSM_PARAMETER_PREFIX)
CONSUMER_SECRET_PARAM_NAME = '/{}/consumer_secret'.format(SSM_PARAMETER_PREFIX)
ACCESS_TOKEN_PARAM_NAME = '/{}/access_token'.format(SSM_PARAMETER_PREFIX)
ACCESS_TOKEN_SECRET_PARAM_NAME = '/{}/access_token_secret'.format(SSM_PARAMETER_PREFIX)
BEARER_TOKEN_PARAM_NAME = '/{}/bearer_token'.format(SSM_PARAMETER_PREFIX)

def handler(event, context):
    """Forward tweets to the parser Lambda function in batches."""
    for batch in _search_batches():
        LAMBDA.invoke(
            FunctionName=TWEET_PROCESSOR_FUNCTION_NAME,
            InvocationType='Event',
            Payload=json.dumps(batch)
        )

def _search_batches():
    since_id = last_id()
    next_token = None

    while True:
        result = search(SEARCH_TEXT, since_id, next_token)
        if result is None or 'data' not in result:
            break

        tweets = _transform_to_v1_format(result)
        size = len(tweets)
        for i in range(0, size, BATCH_SIZE):
            yield tweets[i:min(i + BATCH_SIZE, size)]

        newest_id = result.get('meta', {}).get('newest_id')
        if newest_id is not None:
            update(int(newest_id))

        next_token = result.get('meta', {}).get('next_token')
        if next_token is None:
            break

def _transform_to_v1_format(v2_response):
    """Transform X API v2 response into v1.1-compatible tweet dicts."""
    media_lookup = {}
    for media in v2_response.get('includes', {}).get('media', []):
        media_lookup[media['media_key']] = media

    v1_tweets = []
    for tweet in v2_response.get('data', []):
        media_keys = tweet.get('attachments', {}).get('media_keys', [])
        matched_media = []
        for key in media_keys:
            if key in media_lookup:
                matched_media.append(media_lookup[key])

        v1_tweet = {'full_text': tweet['text']}
        if matched_media:
            v1_tweet['extended_entities'] = {
                'media': [
                    {
                        'type': media['type'],
                        'media_url_https': media.get('url', media.get('preview_image_url', '')),
                        'id_str': str(tweet['id'])
                    }
                    for media in matched_media
                ]
            }
        v1_tweets.append(v1_tweet)

    return v1_tweets

def last_id():
    """Return last checkpoint tweet id."""
    result = TABLE.get_item(
        Key={'id': RECORD_KEY}
    )
    if 'Item' in result:
        return result['Item']['since_id']
    return None


def update(since_id):
    """Update checkpoint to given tweet id."""
    try:
        TABLE.put_item(
            Item={
                'id': RECORD_KEY,
                'since_id': since_id
            },
            ConditionExpression=Or(
                Attr('id').not_exists(),
                Attr('since_id').lt(since_id)
            )
        )
    except ClientError as e:
        if e.response['Error']['Code'] != 'ConditionalCheckFailedException':
            raise


def search(search_text, since_id=None, next_token=None):
    """Search for tweets matching the given search text using X API v2."""
    kwargs = {
        'query': search_text,
        'max_results': 100,
        'expansions': ['attachments.media_keys'],
        'media_fields': ['url', 'type', 'preview_image_url'],
        'tweet_fields': ['text', 'id', 'attachments'],
    }
    if since_id is not None:
        kwargs['since_id'] = since_id
    if next_token is not None:
        kwargs['next_token'] = next_token
    return CLIENT.search_recent_tweets(**kwargs)


def _create_x_client():
    parameter_names = [
            CONSUMER_KEY_PARAM_NAME,
            CONSUMER_SECRET_PARAM_NAME,
            ACCESS_TOKEN_PARAM_NAME,
            ACCESS_TOKEN_SECRET_PARAM_NAME,
            BEARER_TOKEN_PARAM_NAME
    ]
    result = SSM.get_parameters(
        Names=parameter_names,
        WithDecryption=True
    )

    if result['InvalidParameters']:
        raise RuntimeError(
            'Could not find expected SSM parameters containing Twitter/X API keys: {}'.format(parameter_names))

    param_lookup = {param['Name']: param['Value'] for param in result['Parameters']}

    return tweepy.Client(
        bearer_token=param_lookup[BEARER_TOKEN_PARAM_NAME],
        consumer_key=param_lookup[CONSUMER_KEY_PARAM_NAME],
        consumer_secret=param_lookup[CONSUMER_SECRET_PARAM_NAME],
        access_token=param_lookup[ACCESS_TOKEN_PARAM_NAME],
        access_token_secret=param_lookup[ACCESS_TOKEN_SECRET_PARAM_NAME],
        return_type=dict,
        wait_on_rate_limit=True
    )


CLIENT = _create_x_client()
