"""
Yachay Python SDK — OpenAI-compatible client for Yachay (Condor Models) inference.

Quickstart::

    import yachay

    client = yachay.Client(api_key="yck_...")  # or set YACHAY_API_KEY
    response = client.chat.completions.create(
        model="llama-3.1-8b",
        messages=[{"role": "user", "content": "Hello, world!"}],
    )
    print(response.choices[0].message.content)
"""

from ._client import Client
from ._exceptions import APIError, AuthError, RateLimitError, YachayError
from ._models import ChatCompletion, Choice, Message, Model, ModelList, Usage

__version__ = "0.1.4"

__all__ = [
    # Client
    "Client",
    # Errors
    "YachayError",
    "AuthError",
    "RateLimitError",
    "APIError",
    # Response types
    "ChatCompletion",
    "Choice",
    "Message",
    "Model",
    "ModelList",
    "Usage",
    # Meta
    "__version__",
]
