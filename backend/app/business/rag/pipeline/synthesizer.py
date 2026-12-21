"""
Synthesizer component for the RAG pipeline.

Generates responses using LLM with retrieved context.
"""

import time
from typing import AsyncIterator, Dict, List, Optional

from app.platform.logging import get_logger
from app.platform.observability import traced
from app.observability.logging.log_types import LogType
from app.platform.llm.protocol import ILLMProvider, Message
from app.business.rag.pipeline.base import (
    ISynthesizer,
    BuiltContext,
    SynthesisResult,
)
from app.business.rag.exceptions import SynthesisError, LLMProviderError

logger = get_logger(__name__)

# Slow LLM call threshold (5 seconds)
SLOW_LLM_THRESHOLD_MS = 5000


class Synthesizer:
    """
    Generates responses using LLM with context.

    Handles prompt building, LLM calls, and response processing.
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        slow_llm_threshold_ms: int = 5000,
    ):
        """
        Initialize the synthesizer.

        Args:
            llm_provider: LLM provider for generation
            slow_llm_threshold_ms: Threshold in ms for logging slow LLM calls
        """
        self._llm_provider = llm_provider
        self._slow_llm_threshold_ms = slow_llm_threshold_ms

    @traced("synthesis")
    async def synthesize(
        self,
        query: str,
        context: BuiltContext,
        system_prompt: str,
        user_prompt_template: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        include_reasoning: bool = False,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> SynthesisResult:
        """
        Generate response using LLM with context.

        Args:
            query: The user's question
            context: Built context with chunks
            system_prompt: System prompt for the LLM
            user_prompt_template: User prompt template with {query}, {context} placeholders
            temperature: Generation temperature
            max_tokens: Maximum response tokens
            include_reasoning: Whether to request chain of thought
            chat_history: Recent conversation history for multi-turn awareness

        Returns:
            SynthesisResult with response, tokens used, latency

        Raises:
            SynthesisError: If generation fails
        """
        start_time = time.perf_counter()

        logger.info(
            f"{LogType.RAG_SYNTHESIS_STARTED} query_length={len(query)} context_tokens={context.token_count} "
            f"temperature={temperature} max_tokens={max_tokens} include_reasoning={include_reasoning} "
            f"model={self._llm_provider.model_name} provider_id={id(self._llm_provider)}"
        )

        try:
            # Build messages
            messages = self._build_messages(
                query=query,
                context=context.text,
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                include_reasoning=include_reasoning,
                chat_history=chat_history,
            )

            # Generate response
            response = await self._llm_provider.generate(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            latency_ms = int((time.perf_counter() - start_time) * 1000)

            # Log slow LLM calls
            if latency_ms > self._slow_llm_threshold_ms:
                logger.warning(
                    f"{LogType.SLOW_LLM_CALL} latency_ms={latency_ms} threshold_ms={self._slow_llm_threshold_ms} "
                    f"model={self._llm_provider.model_name} tokens_input={response.input_tokens} "
                    f"tokens_output={response.output_tokens}"
                )

            logger.info(
                f"{LogType.RAG_SYNTHESIS_COMPLETED} response_length={len(response.content)} "
                f"tokens_input={response.input_tokens} tokens_output={response.output_tokens} "
                f"latency_ms={latency_ms} finish_reason={response.finish_reason} "
                f"model={self._llm_provider.model_name}"
            )

            return SynthesisResult(
                response=response.content,
                tokens_input=response.input_tokens,
                tokens_output=response.output_tokens,
                latency_ms=latency_ms,
                model=self._llm_provider.model_name,
                finish_reason=response.finish_reason,
            )

        except Exception as e:
            latency_ms = int((time.perf_counter() - start_time) * 1000)

            logger.error(
                f"{LogType.RAG_SYNTHESIS_FAILED} error={str(e)} error_type={type(e).__name__} "
                f"latency_ms={latency_ms} model={self._llm_provider.model_name}",
                exc_info=True,
            )

            # Determine error type
            error_msg = str(e)
            if "rate limit" in error_msg.lower():
                raise LLMProviderError(
                    provider=self._llm_provider.model_name,
                    message="Rate limit exceeded",
                    original_error=e,
                )
            elif "timeout" in error_msg.lower():
                raise LLMProviderError(
                    provider=self._llm_provider.model_name,
                    message="Request timed out",
                    original_error=e,
                )
            else:
                raise SynthesisError(
                    message=f"Failed to generate response: {error_msg}",
                    model=self._llm_provider.model_name,
                    stage="generation",
                    original_error=e,
                )

    async def synthesize_stream(
        self,
        query: str,
        context: BuiltContext,
        system_prompt: str,
        user_prompt_template: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
    ) -> AsyncIterator[str]:
        """
        Stream response tokens from LLM.

        Args:
            query: The user's question
            context: Built context with chunks
            system_prompt: System prompt
            user_prompt_template: User prompt template
            temperature: Generation temperature
            max_tokens: Maximum response tokens

        Yields:
            Response tokens as they're generated

        Raises:
            SynthesisError: If streaming fails
        """
        logger.info(
                f"synthesis_stream_started query_length={len(query)} "
                f"context_tokens={context.token_count} model={self._llm_provider.model_name}"
            )

        try:
            # Build messages
            messages = self._build_messages(
                query=query,
                context=context.text,
                system_prompt=system_prompt,
                user_prompt_template=user_prompt_template,
                include_reasoning=False,
            )

            # Stream response
            async for token in self._llm_provider.generate_stream(  # type: ignore[attr-defined]
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                yield token

            logger.info("synthesis_stream_completed")

        except Exception as e:
            logger.error(
                f"synthesis_stream_failed error={str(e)}",
                exc_info=True,
            )

            raise SynthesisError(
                message=f"Streaming failed: {str(e)}",
                model=self._llm_provider.model_name,
                stage="streaming",
                original_error=e,
            )

    def _build_messages(
        self,
        query: str,
        context: str,
        system_prompt: str,
        user_prompt_template: str,
        include_reasoning: bool = False,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> list[Message]:
        """Build messages for LLM call.

        When chat_history is provided, history messages are inserted
        between the system prompt and the final user message to give
        the LLM conversation awareness.
        """
        # Render user prompt from template
        user_prompt = user_prompt_template.replace("{query}", query)
        user_prompt = user_prompt.replace("{context}", context)

        # Optionally add reasoning instruction
        if include_reasoning:
            user_prompt += "\n\nBefore answering, briefly explain your reasoning step by step."

        messages = [Message.system(system_prompt)]

        # Inject conversation history between system and user messages
        if chat_history:
            for msg in chat_history:
                if msg["role"] == "user":
                    messages.append(Message.user(msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(Message.assistant(msg["content"]))
            logger.debug(f"chat_history_injected messages={len(chat_history)}")

        messages.append(Message.user(user_prompt))

        return messages


class MultiModelSynthesizer:
    """
    Synthesizer that can use multiple models with fallback.

    Useful for handling rate limits or model-specific errors.
    """

    def __init__(
        self,
        primary_provider: ILLMProvider,
        fallback_providers: Optional[list[ILLMProvider]] = None,
    ):
        """
        Initialize multi-model synthesizer.

        Args:
            primary_provider: Primary LLM provider
            fallback_providers: Fallback providers in priority order
        """
        self._primary = Synthesizer(primary_provider)
        self._fallbacks = [
            Synthesizer(p) for p in (fallback_providers or [])
        ]

    async def synthesize(
        self,
        query: str,
        context: BuiltContext,
        system_prompt: str,
        user_prompt_template: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        include_reasoning: bool = False,
    ) -> SynthesisResult:
        """
        Generate response with fallback support.

        Tries primary provider first, then falls back to others.
        """
        synthesizers = [self._primary] + self._fallbacks
        last_error = None

        for i, synthesizer in enumerate(synthesizers):
            try:
                return await synthesizer.synthesize(
                    query=query,
                    context=context,
                    system_prompt=system_prompt,
                    user_prompt_template=user_prompt_template,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    include_reasoning=include_reasoning,
                )
            except (LLMProviderError, SynthesisError) as e:
                last_error = e
                logger.warning(
                    f"synthesizer_fallback attempt={i + 1} total={len(synthesizers)} error={str(e)}"
                )

                # Continue to next provider
                continue

        # All providers failed
        raise last_error or SynthesisError(
            message="All LLM providers failed",
            stage="generation",
        )
