"""Opt-in direct JSON POST transport for the existing Responses request body."""
import sys
import time

import httpx
from openai import APIConnectionError, APITimeoutError
from openai._models import FinalRequestOptions
from openai.types.responses import Response


def create_response(client, request):
    """Preserve request content, SDK retry policy, errors, and response parsing."""
    payload = dict(request, stream=False)
    endpoint = str(client.base_url).rstrip("/")
    if not endpoint.endswith("/responses"):
        endpoint += "/responses"
    headers = {
        "authorization": "Bearer " + client.api_key,
        "content-type": "application/json",
    }
    options = FinalRequestOptions.construct(method="post", url="/responses", json_data=payload)
    if not getattr(client, "_ewb_direct_http_announced", False):
        print("Responses transport: direct HTTP POST; stream=false", file=sys.stderr, flush=True)
        client._ewb_direct_http_announced = True
    for attempt in range(client.max_retries + 1):
        remaining = client.max_retries - attempt
        try:
            response = client._client.post(
                endpoint, headers=headers, json=payload, timeout=client.timeout
            )
        except httpx.TimeoutException as exc:
            if not remaining:
                raise APITimeoutError(request=exc.request) from exc
            time.sleep(client._calculate_retry_timeout(remaining, options))
            continue
        except httpx.RequestError as exc:
            if not remaining:
                raise APIConnectionError(request=exc.request) from exc
            time.sleep(client._calculate_retry_timeout(remaining, options))
            continue
        try:
            if not response.is_success:
                if remaining and client._should_retry(response):
                    delay = client._calculate_retry_timeout(remaining, options, response.headers)
                    response.close()
                    time.sleep(delay)
                    continue
                raise client._make_status_error_from_response(response)
            return client._process_response_data(
                data=response.json(), cast_to=Response, response=response
            )
        finally:
            response.close()
    raise AssertionError("Responses retry loop exhausted without returning or raising")
