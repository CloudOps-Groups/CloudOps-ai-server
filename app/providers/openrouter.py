from openai import APIStatusError

from app.config import OPENROUTER_DEFAULT_MODEL
from .openai import OpenAIProvider

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterProvider(OpenAIProvider):
    """OpenRouter exposes an OpenAI-compatible chat and models API."""

    provider_id = "openrouter"
    display_name = "OpenRouter"
    default_model = OPENROUTER_DEFAULT_MODEL
    base_url = OPENROUTER_BASE_URL

    async def get_models(
        self,
        api_key: str | None = None,
    ) -> list[dict]:
        if not api_key:
            raise ValueError(
                "OpenRouter API key is required"
            )

        client = self._create_client(api_key)

        try:
            models = await client.models.list()

            result: list[dict] = []

            for model in models.data:
                architecture = getattr(
                    model,
                    "architecture",
                    None,
                )

                if isinstance(architecture, dict):
                    output_modalities = architecture.get(
                        "output_modalities"
                    )

                    if (
                        output_modalities
                        and "text" not in output_modalities
                    ):
                        continue

                name = getattr(model, "name", None)

                result.append(
                    {
                        "id": model.id,
                        "name": (
                            name
                            if isinstance(name, str) and name
                            else model.id
                        ),
                    }
                )

            return result

        except APIStatusError as error:
            raise self._models_error(error) from error
