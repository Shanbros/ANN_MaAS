"""Secondary provider route and user-supplied conservative list pricing; no keys read."""
import os
from dataclasses import replace
from urllib.parse import urlsplit
from .api_adapter import load_config, Pricing


def load_qwen_plus_config():
    shared = load_config()
    base = os.getenv('LLM_BASE_URL_2', '')
    model = os.getenv('LLM_MODEL_2', '')
    route = urlsplit(base)
    if route.scheme != 'https' or not route.hostname or route.username or route.password or route.query or route.fragment:
        raise ValueError('Configure a valid HTTPS LLM_BASE_URL_2 without embedded credentials.')
    if model != 'qwen3.7-plus':
        raise ValueError('LLM_MODEL_2 must be qwen3.7-plus for this experiment.')
    return replace(shared, base_url=base, model=model, thinking_type='',
                   credential_variable='LLM_API_KEY_2', enable_thinking=False,
                   min_request_interval_seconds=1.0,
                   pricing=Pricing('CNY', 2.0, 2.0, 8.0, 256000, 6.0, 24.0))
