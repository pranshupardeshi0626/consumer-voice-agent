"""Provider errors that decide whether a review is retried or given up."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cva.providers.base import EmptyReplyError, ProviderError
from cva.providers.gemini import GeminiLLMProvider
from cva.tagging.schemas import BatchTagResponse


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"return_value": SimpleNamespace(text=None)}, EmptyReplyError),
        ({"side_effect": RuntimeError("400 API key not valid")}, ProviderError),
    ],
)
def test_gemini_separates_refusals_from_service_errors(reply, expected) -> None:
    llm = GeminiLLMProvider(api_key="test", model="m", max_retries=0)
    llm._client = MagicMock()
    llm._client.models.generate_content.configure_mock(**reply)
    with pytest.raises(ProviderError) as err:
        llm.generate_structured(system_prompt="s", user_prompt="u", response_schema=BatchTagResponse)
    assert type(err.value) is expected
