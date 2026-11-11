"""The only place the model is chosen. Swap providers (Bedrock, a gateway) here."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def get_model() -> BaseChatModel:
    # temperature is not supported on the 5.5 models, so it is not set.
    return init_chat_model("anthropic:claude-sonnet-5-5")
