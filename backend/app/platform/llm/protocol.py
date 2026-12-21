"""
LLM provider protocol definition.

Defines the interface for LLM providers.
"""

from typing import Protocol, AsyncIterator, List, Optional, Dict, Any, Union
from dataclasses import dataclass, field

# Type alias for multimodal content blocks (OpenAI-compatible format)
ContentPart = Dict[str, Any]


@dataclass
class Message:
    """A message in a conversation.

    Content can be a plain string (text-only) or a list of content blocks
    for multimodal messages (text + images) in OpenAI-compatible format.
    """
    role: str  # "system", "user", "assistant"
    content: Union[str, List[ContentPart]]
    name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def system(cls, content: str) -> "Message":
        """Create a system message."""
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        """Create a user message."""
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str) -> "Message":
        """Create an assistant message."""
        return cls(role="assistant", content=content)

    @classmethod
    def user_with_images(
        cls,
        text: str,
        image_urls: List[str],
    ) -> "Message":
        """Create a user message with text and image content blocks.

        Args:
            text: Text prompt
            image_urls: List of image URLs or base64 data URIs
                        (e.g. "data:image/jpeg;base64,/9j/...")
        """
        content: List[ContentPart] = [{"type": "text", "text": text}]
        for url in image_urls:
            content.append({
                "type": "image_url",
                "image_url": {"url": url},
            })
        return cls(role="user", content=content)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API calls."""
        d: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class LLMResponse:
    """Response from an LLM provider."""
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    latency_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_used(self) -> int:
        """Alias for total_tokens for backwards compatibility."""
        return self.total_tokens


class ILLMProvider(Protocol):
    """
    Interface for LLM providers.

    All LLM provider implementations must implement these methods.
    """

    @property
    def model_name(self) -> str:
        """Get the model name."""
        ...

    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate a response from the LLM.

        Args:
            messages: List of conversation messages
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            **kwargs: Additional provider-specific options

        Returns:
            LLMResponse with generated content and metadata
        """
        ...

    async def generate_stream(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stop: Optional[List[str]] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens from the LLM.

        Args:
            messages: List of conversation messages
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            **kwargs: Additional provider-specific options

        Yields:
            Response tokens as they're generated
        """
        ...

    async def get_embeddings(
        self,
        texts: List[str],
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """
        Get embeddings for texts.

        Args:
            texts: List of texts to embed
            model: Optional embedding model override

        Returns:
            List of embedding vectors
        """
        ...

    async def health_check(self) -> bool:
        """
        Check if the provider is available.

        Returns:
            True if provider is reachable
        """
        ...

    async def close(self) -> None:
        """Close any open connections."""
        ...
