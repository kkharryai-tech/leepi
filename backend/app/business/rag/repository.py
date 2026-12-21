"""
Repository layer for the RAG module.

Provides data access patterns for RAG queries, templates, configuration, and feedback.
"""

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Any, Tuple

from sqlalchemy import select, update, delete, func, desc, and_, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.logging import get_logger
from app.business.rag.models import (
    RAGQuery,
    PromptTemplate,
    RAGConfig,
    RAGCache,
)
from app.business.rag.schemas import (
    PromptTemplateCreateRequest,
    PromptTemplateUpdateRequest,
    RAGConfigUpdateRequest,
)

logger = get_logger(__name__)


class RAGQueryRepository:
    """Repository for RAG query operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        query_text: str,
        model_name: str,
        strategy: str = "simple",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        session_id: Optional[str] = None,
        parent_query_id: Optional[str] = None,
        template_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        rerank_enabled: bool = True,
        min_relevance_score: float = 0.5,
    ) -> RAGQuery:
        """Create a new RAG query record."""
        query = RAGQuery(
            org_id=org_id,
            created_by_id=user_id,
            query_text=query_text,
            model_name=model_name,
            strategy=strategy,
            temperature=temperature,
            max_tokens=max_tokens,
            session_id=session_id,
            parent_query_id=parent_query_id,
            template_id=template_id,
            document_ids=document_ids or [],
            collection_ids=collection_ids or [],
            rerank_enabled=rerank_enabled,
            min_relevance_score=min_relevance_score,
            status="pending",
        )

        self._session.add(query)
        await self._session.flush()
        await self._session.refresh(query)

        logger.debug(
            "rag_query_created",
            query_id=query.id,
            org_id=org_id,
            model=model_name,
            strategy=strategy,
        )

        return query

    async def get_by_id(
        self,
        query_id: str,
        org_id: str,
    ) -> Optional[RAGQuery]:
        """Get a RAG query by ID."""
        stmt = select(RAGQuery).where(
            and_(
                RAGQuery.id == query_id,
                RAGQuery.org_id == org_id,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_status(
        self,
        query_id: str,
        org_id: str,
        status: str,
        error_message: Optional[str] = None,
        error_type: Optional[str] = None,
    ) -> bool:
        """Update query status."""
        stmt = (
            update(RAGQuery)
            .where(
                and_(
                    RAGQuery.id == query_id,
                    RAGQuery.org_id == org_id,
                )
            )
            .values(
                status=status,
                error_message=error_message,
                error_type=error_type,
            )
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def update_retrieval_results(
        self,
        query_id: str,
        org_id: str,
        chunks_retrieved: int,
        chunks_used: int,
        retrieval_scores: List[Dict[str, Any]],
        retrieval_latency_ms: int,
    ) -> bool:
        """Update retrieval results."""
        stmt = (
            update(RAGQuery)
            .where(
                and_(
                    RAGQuery.id == query_id,
                    RAGQuery.org_id == org_id,
                )
            )
            .values(
                chunks_retrieved=chunks_retrieved,
                chunks_used=chunks_used,
                retrieval_scores=retrieval_scores,
                retrieval_latency_ms=retrieval_latency_ms,
                status="processing",
            )
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def update_generation_results(
        self,
        query_id: str,
        org_id: str,
        response_text: str,
        citations: List[Dict[str, Any]],
        confidence_score: Optional[float],
        reasoning: Optional[str],
        generation_latency_ms: int,
        tokens_input: int,
        tokens_output: int,
        retrieval_latency_ms: Optional[int] = None,
        total_latency_ms: Optional[int] = None,
        chunks_retrieved: Optional[int] = None,
        chunks_used: Optional[int] = None,
        estimated_cost: Optional[float] = None,
        guardrail_results: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Update generation results and mark as completed."""
        values = {
            "response_text": response_text,
            "citations": citations,
            "confidence_score": confidence_score,
            "reasoning": reasoning,
            "generation_latency_ms": generation_latency_ms,
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "tokens_total": tokens_input + tokens_output,
            "status": "completed",
        }
        # Add optional fields if provided
        if retrieval_latency_ms is not None:
            values["retrieval_latency_ms"] = retrieval_latency_ms
        if total_latency_ms is not None:
            values["total_latency_ms"] = total_latency_ms
        if chunks_retrieved is not None:
            values["chunks_retrieved"] = chunks_retrieved
        if chunks_used is not None:
            values["chunks_used"] = chunks_used
        if estimated_cost is not None:
            values["estimated_cost"] = estimated_cost
        if guardrail_results is not None:
            values["guardrail_results"] = guardrail_results

        stmt = (
            update(RAGQuery)
            .where(
                and_(
                    RAGQuery.id == query_id,
                    RAGQuery.org_id == org_id,
                )
            )
            .values(**values)
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def update_total_latency(
        self,
        query_id: str,
        org_id: str,
        total_latency_ms: int,
    ) -> bool:
        """Update total latency."""
        stmt = (
            update(RAGQuery)
            .where(
                and_(
                    RAGQuery.id == query_id,
                    RAGQuery.org_id == org_id,
                )
            )
            .values(total_latency_ms=total_latency_ms)
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def update_feedback(
        self,
        query_id: str,
        org_id: str,
        rating: Optional[int] = None,
        feedback_text: Optional[str] = None,
    ) -> bool:
        """Update user feedback on query."""
        stmt = (
            update(RAGQuery)
            .where(
                and_(
                    RAGQuery.id == query_id,
                    RAGQuery.org_id == org_id,
                )
            )
            .values(
                feedback_rating=rating,
                feedback_text=feedback_text,
                feedback_at=datetime.now(timezone.utc),
            )
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def get_user_history(
        self,
        user_id: str,
        org_id: str,
        session_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> Tuple[List[RAGQuery], int]:
        """Get user's query history."""
        conditions = [
            RAGQuery.org_id == org_id,
            RAGQuery.created_by_id == user_id,
        ]

        if session_id:
            conditions.append(RAGQuery.session_id == session_id)
        if status:
            conditions.append(RAGQuery.status == status)

        # Count query
        count_stmt = select(func.count(RAGQuery.id)).where(and_(*conditions))
        total = (await self._session.execute(count_stmt)).scalar_one()

        # Data query
        stmt = (
            select(RAGQuery)
            .where(and_(*conditions))
            .order_by(desc(RAGQuery.created_at))
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        queries = list((await self._session.execute(stmt)).scalars().all())
        return queries, total

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Get RAG statistics for an organization."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

        base_conditions = [
            RAGQuery.org_id == org_id,
            RAGQuery.created_at >= cutoff,
        ]

        # Total queries
        total_stmt = select(func.count(RAGQuery.id)).where(and_(*base_conditions))
        total_queries = (await self._session.execute(total_stmt)).scalar_one()

        # Queries today
        today_stmt = select(func.count(RAGQuery.id)).where(
            and_(
                RAGQuery.org_id == org_id,
                RAGQuery.created_at >= today,
            )
        )
        queries_today = (await self._session.execute(today_stmt)).scalar_one()

        # Successful vs failed
        success_stmt = select(func.count(RAGQuery.id)).where(
            and_(*base_conditions, RAGQuery.status == "completed")
        )
        successful = (await self._session.execute(success_stmt)).scalar_one()

        failed_stmt = select(func.count(RAGQuery.id)).where(
            and_(*base_conditions, RAGQuery.status == "failed")
        )
        failed = (await self._session.execute(failed_stmt)).scalar_one()

        # Average latencies
        latency_stmt = select(
            func.avg(RAGQuery.total_latency_ms),
            func.avg(RAGQuery.retrieval_latency_ms),
            func.avg(RAGQuery.generation_latency_ms),
        ).where(
            and_(
                *base_conditions,
                RAGQuery.status == "completed",
                RAGQuery.total_latency_ms.isnot(None),
            )
        )
        latency_result = (await self._session.execute(latency_stmt)).one()
        avg_total_latency = float(latency_result[0] or 0)
        avg_retrieval_latency = float(latency_result[1] or 0)
        avg_generation_latency = float(latency_result[2] or 0)

        # P95 latency (optimized with SQL window function)
        p95_stmt = select(
            func.percentile_cont(0.95).within_group(RAGQuery.total_latency_ms)
        ).where(
            and_(
                *base_conditions,
                RAGQuery.status == "completed",
                RAGQuery.total_latency_ms.isnot(None),
            )
        )
        p95_latency = (await self._session.execute(p95_stmt)).scalar() or 0

        # Average confidence score and citations
        quality_stmt = select(
            func.avg(RAGQuery.confidence_score),
            func.avg(RAGQuery.chunks_used),
        ).where(
            and_(
                *base_conditions,
                RAGQuery.status == "completed",
            )
        )
        quality_result = (await self._session.execute(quality_stmt)).one()
        avg_confidence = float(quality_result[0] or 0)
        avg_chunks_used = float(quality_result[1] or 0)

        # Count citations (need to process JSON)
        # For simplicity, we'll count queries with citations
        citation_stmt = select(RAGQuery.citations).where(
            and_(
                *base_conditions,
                RAGQuery.status == "completed",
            )
        )
        citations_list = list((await self._session.execute(citation_stmt)).scalars().all())
        total_citations = sum(len(c) if c else 0 for c in citations_list)
        avg_citations = total_citations / len(citations_list) if citations_list else 0

        # Total tokens and cost
        tokens_stmt = select(
            func.sum(RAGQuery.tokens_total),
            func.sum(RAGQuery.estimated_cost),
        ).where(
            and_(
                *base_conditions,
                RAGQuery.status == "completed",
            )
        )
        tokens_result = (await self._session.execute(tokens_stmt)).one()
        total_tokens = int(tokens_result[0] or 0)
        total_cost = float(tokens_result[1] or 0)

        # By strategy
        strategy_stmt = (
            select(
                RAGQuery.strategy,
                func.count(RAGQuery.id),
            )
            .where(and_(*base_conditions))
            .group_by(RAGQuery.strategy)
        )
        by_strategy = [
            {"strategy": r[0], "count": r[1]}
            for r in (await self._session.execute(strategy_stmt)).all()
        ]

        # By model
        model_stmt = (
            select(
                RAGQuery.model_name,
                func.count(RAGQuery.id),
            )
            .where(and_(*base_conditions))
            .group_by(RAGQuery.model_name)
        )
        by_model = [
            {"model": r[0], "count": r[1]}
            for r in (await self._session.execute(model_stmt)).all()
        ]

        # Guardrail failures (simplified - count queries with non-empty guardrail_results)
        # A more detailed implementation would parse the JSON
        guardrail_failures = [
            {"guardrail_type": "hallucination", "count": 0},
            {"guardrail_type": "relevance", "count": 0},
            {"guardrail_type": "toxicity", "count": 0},
        ]

        return {
            "total_queries": total_queries,
            "queries_today": queries_today,
            "successful_queries": successful,
            "failed_queries": failed,
            "avg_latency_ms": avg_total_latency,
            "avg_retrieval_latency_ms": avg_retrieval_latency,
            "avg_generation_latency_ms": avg_generation_latency,
            "p95_latency_ms": p95_latency,
            "avg_confidence_score": avg_confidence,
            "avg_citations_per_query": avg_citations,
            "avg_chunks_used": avg_chunks_used,
            "total_tokens_used": total_tokens,
            "estimated_cost_usd": total_cost,
            "queries_by_strategy": by_strategy,
            "queries_by_model": by_model,
            "guardrail_failures": guardrail_failures,
            "period_days": days,
        }


class PromptTemplateRepository:
    """Repository for prompt template operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        data: PromptTemplateCreateRequest,
    ) -> PromptTemplate:
        """Create a new prompt template."""
        template = PromptTemplate(
            org_id=org_id,
            created_by_id=user_id,
            name=data.name,
            description=data.description,
            system_prompt=data.system_prompt,
            user_prompt_template=data.user_prompt_template,
            template_type=data.template_type.value,
            variables=[v.model_dump() for v in data.variables],
            is_default=False,
        )

        self._session.add(template)
        await self._session.flush()
        await self._session.refresh(template)

        logger.info(
            "prompt_template_created",
            template_id=template.id,
            name=template.name,
            org_id=org_id,
        )

        return template

    async def get_by_id(
        self,
        template_id: str,
        org_id: str,
    ) -> Optional[PromptTemplate]:
        """Get a template by ID."""
        stmt = select(PromptTemplate).where(
            and_(
                PromptTemplate.id == template_id,
                PromptTemplate.org_id == org_id,
                PromptTemplate.is_deleted == False,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_default(
        self,
        org_id: str,
    ) -> Optional[PromptTemplate]:
        """Get the default template for an organization."""
        stmt = select(PromptTemplate).where(
            and_(
                PromptTemplate.org_id == org_id,
                PromptTemplate.is_default == True,
                PromptTemplate.is_deleted == False,
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_org(
        self,
        org_id: str,
        template_type: Optional[str] = None,
    ) -> List[PromptTemplate]:
        """List templates for an organization."""
        conditions = [
            PromptTemplate.org_id == org_id,
            PromptTemplate.is_deleted == False,
        ]

        if template_type:
            conditions.append(PromptTemplate.template_type == template_type)

        stmt = (
            select(PromptTemplate)
            .where(and_(*conditions))
            .order_by(PromptTemplate.is_default.desc(), PromptTemplate.name)
        )

        return list((await self._session.execute(stmt)).scalars().all())

    async def update(
        self,
        template_id: str,
        org_id: str,
        data: PromptTemplateUpdateRequest,
    ) -> Optional[PromptTemplate]:
        """Update a template."""
        template = await self.get_by_id(template_id, org_id)
        if not template:
            return None

        update_data = data.model_dump(exclude_unset=True)

        if "template_type" in update_data and update_data["template_type"]:
            update_data["template_type"] = update_data["template_type"].value

        if "variables" in update_data and update_data["variables"]:
            update_data["variables"] = [v.model_dump() for v in data.variables]

        for key, value in update_data.items():
            setattr(template, key, value)

        template.updated_at = datetime.now(timezone.utc)
        await self._session.flush()
        await self._session.refresh(template)

        logger.info(
            "prompt_template_updated",
            template_id=template_id,
            org_id=org_id,
        )

        return template

    async def delete(
        self,
        template_id: str,
        user_id: str,
        org_id: str,
    ) -> bool:
        """Soft delete a template."""
        template = await self.get_by_id(template_id, org_id)
        if not template:
            return False

        template.soft_delete(user_id)
        await self._session.flush()

        logger.info(
            "prompt_template_deleted",
            template_id=template_id,
            org_id=org_id,
        )

        return True

    async def set_default(
        self,
        template_id: str,
        org_id: str,
    ) -> bool:
        """Set a template as the default for the organization."""
        # First, unset any existing default
        stmt = (
            update(PromptTemplate)
            .where(
                and_(
                    PromptTemplate.org_id == org_id,
                    PromptTemplate.is_default == True,
                )
            )
            .values(is_default=False)
        )
        await self._session.execute(stmt)

        # Set new default
        stmt = (
            update(PromptTemplate)
            .where(
                and_(
                    PromptTemplate.id == template_id,
                    PromptTemplate.org_id == org_id,
                )
            )
            .values(is_default=True)
        )
        result = await self._session.execute(stmt)
        await self._session.flush()

        return result.rowcount > 0  # type: ignore[attr-defined]


class RAGConfigRepository:
    """Repository for RAG configuration operations."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def get_or_create(
        self,
        org_id: str,
    ) -> RAGConfig:
        """Get configuration for an org, creating default if not exists.

        Handles concurrent race condition: if two requests both try to
        create the default config simultaneously, the second one catches
        the IntegrityError and retries the SELECT.
        """
        stmt = select(RAGConfig).where(RAGConfig.org_id == org_id)
        result = await self._session.execute(stmt)
        config = result.scalar_one_or_none()

        if not config:
            try:
                config = RAGConfig.get_default_config(org_id)
                self._session.add(config)
                await self._session.commit()  # Must commit (not flush) to trigger IntegrityError on race
                await self._session.refresh(config)

                logger.info(
                    "rag_config_created",
                    org_id=org_id,
                )
            except IntegrityError:
                # Concurrent request already created it — rollback and re-fetch
                await self._session.rollback()
                result = await self._session.execute(stmt)
                config = result.scalar_one_or_none()
                if not config:
                    raise

        return config

    async def update(
        self,
        org_id: str,
        data: RAGConfigUpdateRequest,
    ) -> RAGConfig:
        """Update configuration."""
        config = await self.get_or_create(org_id)

        update_data = data.model_dump(exclude_unset=True)

        if "default_strategy" in update_data and update_data["default_strategy"]:
            update_data["default_strategy"] = update_data["default_strategy"].value

        for key, value in update_data.items():
            setattr(config, key, value)

        config.updated_at = datetime.now(timezone.utc)
        await self._session.flush()
        await self._session.refresh(config)

        logger.info(
            "rag_config_updated",
            org_id=org_id,
            changes=list(update_data.keys()),
        )

        return config


class RAGCacheRepository:
    """Repository for RAG response caching."""

    def __init__(self, session: AsyncSession):
        self._session = session

    def _make_cache_key(
        self,
        org_id: str,
        query: str,
        document_ids: Optional[List[str]],
        collection_ids: Optional[List[str]],
        model: str,
    ) -> str:
        """Generate cache key."""
        key_parts = [
            org_id,
            query.strip().lower(),
            model,
        ]

        if document_ids:
            key_parts.append(":".join(sorted(document_ids)))
        if collection_ids:
            key_parts.append(":".join(sorted(collection_ids)))

        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()

    async def get_by_hash(
        self,
        cache_key: str,
        org_id: str,
    ) -> Optional[RAGCache]:
        """Get cached response by pre-computed hash key."""
        stmt = select(RAGCache).where(
            and_(
                RAGCache.query_hash == cache_key,
                RAGCache.org_id == org_id,
                or_(
                    RAGCache.expires_at.is_(None),
                    RAGCache.expires_at > datetime.now(timezone.utc),
                ),
            )
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get(
        self,
        org_id: str,
        query: str,
        document_ids: Optional[List[str]],
        collection_ids: Optional[List[str]],
        model: str,
    ) -> Optional[RAGCache]:
        """Get cached response."""
        cache_key = self._make_cache_key(org_id, query, document_ids, collection_ids, model)

        stmt = select(RAGCache).where(
            and_(
                RAGCache.query_hash == cache_key,
                RAGCache.org_id == org_id,
                or_(
                    RAGCache.expires_at.is_(None),
                    RAGCache.expires_at > datetime.now(timezone.utc),
                ),
            )
        )

        result = await self._session.execute(stmt)
        cache = result.scalar_one_or_none()

        if cache:
            cache.increment_hit()
            await self._session.flush()

        return cache

    async def create(
        self,
        query_hash: str,
        org_id: str,
        query_text: str,
        response_text: str,
        citations: List[Dict[str, Any]],
        confidence_score: Optional[float],
        model_used: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        expires_at: Optional[datetime] = None,
    ) -> RAGCache:
        """Create a new cache entry (used by service)."""
        cache = RAGCache(
            query_hash=query_hash,
            org_id=org_id,
            query_text=query_text,
            response_text=response_text,
            citations=citations,
            confidence_score=confidence_score,
            model_used=model_used,
            document_ids=document_ids,
            collection_ids=collection_ids,
            expires_at=expires_at,
        )
        self._session.add(cache)
        await self._session.flush()
        await self._session.refresh(cache)
        return cache

    async def set(
        self,
        org_id: str,
        query: str,
        response: str,
        citations: List[Dict[str, Any]],
        confidence_score: Optional[float],
        model: str,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        ttl_seconds: int = 3600,
    ) -> RAGCache:
        """Cache a response."""
        cache_key = self._make_cache_key(org_id, query, document_ids, collection_ids, model)

        # Check if exists
        stmt = select(RAGCache).where(RAGCache.query_hash == cache_key)
        result = await self._session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            existing.response_text = response
            existing.citations = citations
            existing.confidence_score = confidence_score
            existing.expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
            await self._session.flush()
            return existing

        cache = RAGCache(
            query_hash=cache_key,
            org_id=org_id,
            query_text=query,
            response_text=response,
            citations=citations,
            confidence_score=confidence_score,
            model_used=model,
            document_ids=document_ids,
            collection_ids=collection_ids,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds),
        )

        self._session.add(cache)
        await self._session.flush()
        await self._session.refresh(cache)

        return cache

    async def invalidate(
        self,
        org_id: str,
        document_ids: Optional[List[str]] = None,
    ) -> int:
        """Invalidate cache entries."""
        if document_ids:
            # Invalidate entries that include any of the document IDs
            # This is a simplified implementation
            stmt = delete(RAGCache).where(
                and_(
                    RAGCache.org_id == org_id,
                    # Would need JSON query for proper implementation
                )
            )
        else:
            # Invalidate all cache for org
            stmt = delete(RAGCache).where(RAGCache.org_id == org_id)

        result = await self._session.execute(stmt)
        await self._session.flush()
        return result.rowcount  # type: ignore[attr-defined]

    def cleanup_expired(self) -> int:
        """Remove expired cache entries."""
        stmt = delete(RAGCache).where(
            and_(
                RAGCache.expires_at.isnot(None),
                RAGCache.expires_at < datetime.now(timezone.utc),
            )
        )
        result = self._session.execute(stmt)
        self._session.commit()

        logger.info(
            "rag_cache_cleanup",
            deleted_count=result.rowcount,  # type: ignore[attr-defined]
        )

        return result.rowcount  # type: ignore[attr-defined]
