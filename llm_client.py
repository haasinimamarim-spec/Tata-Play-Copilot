
import os
import time

import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://api.openai.com/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request, retry rate limits, and return the assistant text."""

    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        import requests

        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError("Please set the LLM_API_KEY environment variable.")

        url = LIVE_URL
        post = requests.post
    else:
        api_key = os.getenv("LLM_API_KEY", "mock-key")
        url = mock_llm.URL
        post = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(4):
        response = post(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Note: The response was cut short because of the token limit.")

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < 3:
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue

            raise RuntimeError("Rate limit exceeded after 3 retries.")

        raise RuntimeError(
            f"LLM request failed: HTTP {response.status_code} - "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed.")
