"""The only place the model is chosen. Every model is reached through AWS Bedrock (Converse API)."""

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

# A Bedrock inference profile id. List the ones the account can see:
#   aws bedrock list-inference-profiles --query 'inferenceProfileSummaries[].inferenceProfileId'
# SHORTCUT: Llama is the default only because Claude on Bedrock is not yet enabled for this AWS
# account. Real fix: complete Anthropic model access in the Bedrock console, then compare
# us.anthropic.claude-sonnet-5-5 / claude-haiku-5-5 with compare_models.py and pick from the results.
DEFAULT_MODEL = "us.meta.llama4-maverick-17b-instruct-v1:0"


def get_model(name: str | None = None) -> BaseChatModel:
    """name is a Bedrock inference profile id. Order: argument, TRAVEL_AGENT_MODEL, then the default.

    Run the POC on another model without editing code:
        TRAVEL_AGENT_MODEL=us.amazon.nova-pro-v1:0 uv run python trip_workflow.py

    Auth is the AWS identity and region from ~/.aws (an IAM role in production); there is no API key.
    """
    model_id = name or os.environ.get("TRAVEL_AGENT_MODEL") or DEFAULT_MODEL
    return init_chat_model(model_id, model_provider="bedrock_converse")
