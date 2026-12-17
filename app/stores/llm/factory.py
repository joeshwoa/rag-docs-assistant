"""Pick providers from settings (the "LLM factory")."""

from ...core.config import Settings
from .base import EmbeddingProvider, GenerationProvider


class LLMProviderFactory:
    def __init__(self, settings: Settings):
        self.s = settings

    def generation(self) -> GenerationProvider | None:
        s = self.s
        backend = s.generation_backend.lower()
        if backend == "none":
            return None
        if backend == "openai":
            # Ollama and other local servers need no key; hosted APIs do.
            if not s.generation_api_key and "localhost" not in s.generation_base_url and "ollama" not in s.generation_base_url:
                return None
            from .providers.openai_compat import OpenAIGeneration

            return OpenAIGeneration(s.generation_base_url, s.generation_api_key, s.generation_model,
                                    s.generation_temperature, s.generation_max_tokens)
        if backend == "cohere":
            if not s.cohere_api_key:
                return None
            from .providers.cohere import CohereGeneration

            return CohereGeneration(s.cohere_base_url, s.cohere_api_key, s.generation_model,
                                    s.generation_temperature, s.generation_max_tokens)
        raise ValueError(f"Unknown GENERATION_BACKEND '{s.generation_backend}' (openai, cohere, none)")

    def embedding(self) -> EmbeddingProvider:
        s = self.s
        backend = s.embedding_backend.lower()
        if backend == "openai":
            from .providers.openai_compat import OpenAIEmbedding

            return OpenAIEmbedding(s.embedding_base_url, s.embedding_api_key, s.embedding_model, s.embedding_dim)
        if backend == "cohere":
            from .providers.cohere import CohereEmbedding

            return CohereEmbedding(s.cohere_base_url, s.cohere_api_key, s.embedding_model, s.embedding_dim)
        if backend == "local":
            from .providers.local import SentenceTransformerEmbedding

            return SentenceTransformerEmbedding(s.embedding_model, s.embedding_dim)
        if backend == "hash":
            from .providers.local import HashingEmbedding

            return HashingEmbedding(s.embedding_dim)
        raise ValueError(f"Unknown EMBEDDING_BACKEND '{s.embedding_backend}' (openai, cohere, local, hash)")
