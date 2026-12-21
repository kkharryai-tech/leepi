"""
Repository layer for the Search module.

Provides data access for SearchHistory and SavedSearch entities
with proper tenant isolation and soft delete support.
"""

from datetime import datetime, timedelta
from typing import Optional, List, Protocol, Dict, Any, Tuple

from sqlalchemy import delete, select, func, and_, or_, desc, asc
from sqlalchemy.ext.asyncio import AsyncSession

from app.business.search.models import SearchHistory, SavedSearch
from app.business.search.schemas import (
    SearchFilters,
    SearchHistoryItem,
    SearchHistoryResponse,
    SavedSearchCreate,
    SavedSearchUpdate,
    SavedSearchResponse,
    SearchStatsResponse,
    PopularQueryItem,
    SearchTypeStats,
    SearchType,
)


class ISearchHistoryRepository(Protocol):
    """Protocol for search history data access."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        query: str,
        search_type: str,
        result_count: int,
        top_document_ids: List[str],
        latency_ms: int,
        **kwargs,
    ) -> SearchHistory:
        """Create a search history record."""
        ...

    async def get_by_id(
        self,
        history_id: str,
        org_id: str,
        ) -> Optional[SearchHistory]:
        """Get a search history record by ID."""
        ...

    async def get_user_history(
        self,
        user_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        search_type: Optional[str] = None,
    ) -> Tuple[List[SearchHistory], int]:
        """Get paginated search history for a user."""
        ...

    async def update_feedback(
        self,
        history_id: str,
        org_id: str,
        clicked_result_index: Optional[int] = None,
        result_helpful: Optional[bool] = None,
    ) -> Optional[SearchHistory]:
        """Update feedback on a search history record."""
        ...

    async def delete_user_history(
        self,
        user_id: str,
        org_id: str,
        before_date: Optional[datetime] = None,
        search_type: Optional[str] = None,
    ) -> int:
        """Delete search history for a user. Returns count of deleted records."""
        ...

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Get search statistics for an organization."""
        ...


class ISavedSearchRepository(Protocol):
    """Protocol for saved search data access."""

    async def create(
        self,
        org_id: str,
        user_id: str,
        data: SavedSearchCreate,
    ) -> SavedSearch:
        """Create a saved search."""
        ...

    async def get_by_id(
        self,
        saved_search_id: str,
        org_id: str,
    ) -> Optional[SavedSearch]:
        """Get a saved search by ID."""
        ...

    async def get_by_name(
        self,
        name: str,
        user_id: str,
        org_id: str,
    ) -> Optional[SavedSearch]:
        """Get a saved search by name for a user."""
        ...

    async def list_for_user(
        self,
        user_id: str,
        org_id: str,
        include_shared: bool = True,
    ) -> List[SavedSearch]:
        """List saved searches for a user."""
        ...

    async def update(
        self,
        saved_search_id: str,
        org_id: str,
        data: SavedSearchUpdate,
    ) -> Optional[SavedSearch]:
        """Update a saved search."""
        ...

    async def delete(
        self,
        saved_search_id: str,
        user_id: str,
        org_id: str,
    ) -> bool:
        """Soft delete a saved search."""
        ...

    async def increment_usage(
        self,
        saved_search_id: str,
        org_id: str,
    ) -> Optional[SavedSearch]:
        """Increment usage count for a saved search."""
        ...


class SearchHistoryRepository:
    """SQLAlchemy implementation of search history repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        query: str,
        search_type: str,
        result_count: int,
        top_document_ids: List[str],
        latency_ms: int,
        embedding_latency_ms: Optional[int] = None,
        search_latency_ms: Optional[int] = None,
        rerank_latency_ms: Optional[int] = None,
        filters_json: Optional[Dict[str, Any]] = None,
        document_ids: Optional[List[str]] = None,
        collection_ids: Optional[List[str]] = None,
        rerank_enabled: bool = False,
        reranker_type: Optional[str] = None,
        min_score: Optional[float] = None,
        max_score: Optional[float] = None,
        avg_score: Optional[float] = None,
    ) -> SearchHistory:
        """Create a search history record."""
        history = SearchHistory(
            org_id=org_id,
            created_by_id=user_id,
            query=query,
            search_type=search_type,
            result_count=result_count,
            top_document_ids=top_document_ids,
            latency_ms=latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            search_latency_ms=search_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            filters_json=filters_json or {},
            document_ids=document_ids,
            collection_ids=collection_ids,
            rerank_enabled=rerank_enabled,
            reranker_type=reranker_type,
            min_score=min_score,
            max_score=max_score,
            avg_score=avg_score,
        )
        self.session.add(history)
        await self.session.commit()
        await self.session.refresh(history)
        return history

    async def get_by_id(
        self,
        history_id: str,
        org_id: str,
    ) -> Optional[SearchHistory]:
        """Get a search history record by ID."""
        return (await self.session.execute(
            select(SearchHistory).where(
                and_(
                    SearchHistory.id == history_id,
                    SearchHistory.org_id == org_id,
                )
            )
        )).scalar_one_or_none()

    async def get_user_history(
        self,
        user_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
        search_type: Optional[str] = None,
    ) -> Tuple[List[SearchHistory], int]:
        """Get paginated search history for a user."""
        # Base query
        conditions = [
            SearchHistory.org_id == org_id,
            SearchHistory.created_by_id == user_id,
        ]

        if search_type:
            conditions.append(SearchHistory.search_type == search_type)

        base_query = select(SearchHistory).where(and_(*conditions))

        # Get total count
        count_query = select(func.count()).select_from(
            base_query.subquery()
        )
        total = (await self.session.execute(count_query)).scalar() or 0

        # Get paginated results
        offset = (page - 1) * page_size
        results = (await self.session.execute(
            base_query.order_by(desc(SearchHistory.created_at))
            .offset(offset)
            .limit(page_size)
        )).scalars().all()

        return list(results), total

    async def update_feedback(
        self,
        history_id: str,
        org_id: str,
        clicked_result_index: Optional[int] = None,
        result_helpful: Optional[bool] = None,
    ) -> Optional[SearchHistory]:
        """Update feedback on a search history record."""
        history = await self.get_by_id(history_id, org_id)
        if not history:
            return None

        history.record_feedback(
            clicked_index=clicked_result_index,
            helpful=result_helpful,
        )
        # FIX: Use await for async session commit and refresh
        # The session.flush() is replaced by commit() to persist changes
        await self.session.commit()
        await self.session.refresh(history)
        return history

    async def delete_user_history(
        self,
        user_id: str,
        org_id: str,
        before_date: Optional[datetime] = None,
        search_type: Optional[str] = None,
    ) -> int:
        """Delete search history for a user. Returns count of deleted records."""
        conditions = [
            SearchHistory.org_id == org_id,
            SearchHistory.created_by_id == user_id,
        ]

        if before_date:
            conditions.append(SearchHistory.created_at < before_date)
        if search_type:
            conditions.append(SearchHistory.search_type == search_type)

        # Bulk delete — single DELETE statement instead of N individual deletes
        result = await self.session.execute(
            delete(SearchHistory).where(and_(*conditions))
        )
        await self.session.commit()
        return result.rowcount

    async def get_stats(
        self,
        org_id: str,
        days: int = 30,
    ) -> Dict[str, Any]:
        """Get search statistics for an organization."""
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

        # Total searches
        total_query = select(func.count()).select_from(SearchHistory).where(
            and_(
                SearchHistory.org_id == org_id,
                SearchHistory.created_at >= cutoff_date,
            )
        )
        total_searches = (await self.session.execute(total_query)).scalar() or 0

        # Searches today
        today_query = select(func.count()).select_from(SearchHistory).where(
            and_(
                SearchHistory.org_id == org_id,
                SearchHistory.created_at >= today_start,
            )
        )
        searches_today = (await self.session.execute(today_query)).scalar() or 0

        # Average latency
        latency_query = select(func.avg(SearchHistory.latency_ms)).where(
            and_(
                SearchHistory.org_id == org_id,
                SearchHistory.created_at >= cutoff_date,
            )
        )
        avg_latency = (await self.session.execute(latency_query)).scalar() or 0.0

        # Average results per search
        results_query = select(func.avg(SearchHistory.result_count)).where(
            and_(
                SearchHistory.org_id == org_id,
                SearchHistory.created_at >= cutoff_date,
            )
        )
        avg_results = (await self.session.execute(results_query)).scalar() or 0.0

        # Popular queries (group by query, count occurrences)
        popular_query = (
            select(
                SearchHistory.query,
                func.count().label("count"),
                func.avg(SearchHistory.latency_ms).label("avg_latency"),
                func.avg(SearchHistory.result_count).label("avg_results"),
            )
            .where(
                and_(
                    SearchHistory.org_id == org_id,
                    SearchHistory.created_at >= cutoff_date,
                )
            )
            .group_by(SearchHistory.query)
            .order_by(desc("count"))
            .limit(10)
        )
        popular_rows = (await self.session.execute(popular_query)).all()
        popular_queries = [
            {
                "query": row[0],
                "count": row[1],
                "avg_latency_ms": float(row[2] or 0),
                "avg_result_count": float(row[3] or 0),
            }
            for row in popular_rows
        ]

        # Search type distribution
        type_query = (
            select(
                SearchHistory.search_type,
                func.count().label("count"),
                func.avg(SearchHistory.latency_ms).label("avg_latency"),
            )
            .where(
                and_(
                    SearchHistory.org_id == org_id,
                    SearchHistory.created_at >= cutoff_date,
                )
            )
            .group_by(SearchHistory.search_type)
        )
        type_rows = (await self.session.execute(type_query)).all()
        type_distribution = [
            {
                "search_type": row[0],
                "count": row[1],
                "avg_latency_ms": float(row[2] or 0),
            }
            for row in type_rows
        ]

        # Helpful rate
        helpful_query = select(
            func.count().filter(SearchHistory.result_helpful == True),  # noqa: E712
            func.count().filter(SearchHistory.result_helpful.isnot(None)),
        ).where(
            and_(
                SearchHistory.org_id == org_id,
                SearchHistory.created_at >= cutoff_date,
            )
        )
        helpful_row = (await self.session.execute(helpful_query)).one()
        helpful_count, total_feedback = helpful_row
        helpful_rate = (helpful_count / total_feedback * 100) if total_feedback > 0 else 0.0

        # Click-through rate
        click_query = select(
            func.count().filter(SearchHistory.clicked_result_index.isnot(None)),
            func.count(),
        ).where(
            and_(
                SearchHistory.org_id == org_id,
                SearchHistory.created_at >= cutoff_date,
            )
        )
        click_row = (await self.session.execute(click_query)).one()
        click_count, total_clicks = click_row
        click_rate = (click_count / total_clicks * 100) if total_clicks > 0 else 0.0

        return {
            "total_searches": total_searches,
            "searches_today": searches_today,
            "avg_latency_ms": float(avg_latency),
            "avg_results_per_search": float(avg_results),
            "popular_queries": popular_queries,
            "search_type_distribution": type_distribution,
            "helpful_rate": float(helpful_rate),
            "click_through_rate": float(click_rate),
        }

    async def get_suggestions_from_history(
        self,
        user_id: str,
        org_id: str,
        query_prefix: str,
        limit: int = 5,
    ) -> List[str]:
        """Get search suggestions from history."""
        query = (
            select(SearchHistory.query)
            .where(
                and_(
                    SearchHistory.org_id == org_id,
                    SearchHistory.created_by_id == user_id,
                    SearchHistory.query.ilike(f"{query_prefix}%"),
                )
            )
            .group_by(SearchHistory.query)
            .order_by(desc(func.count()))
            .limit(limit)
        )
        rows = (await self.session.execute(query)).scalars().all()
        return list(rows)


class SavedSearchRepository:
    """SQLAlchemy implementation of saved search repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        org_id: str,
        user_id: str,
        data: SavedSearchCreate,
    ) -> SavedSearch:
        """Create a saved search."""
        saved_search = SavedSearch(
            org_id=org_id,
            created_by_id=user_id,
            name=data.name,
            description=data.description,
            query_template=data.query_template,
            search_type=data.search_type.value if isinstance(data.search_type, SearchType) else data.search_type,
            document_ids=data.document_ids,
            collection_ids=data.collection_ids,
            filters_json=data.filters.model_dump() if data.filters else {},
            top_k=data.top_k,
            rerank_enabled=data.rerank_enabled,
            semantic_weight=data.semantic_weight,
            bm25_weight=data.bm25_weight,
            is_shared=data.is_shared,
            shared_with_org=data.is_shared,
        )
        self.session.add(saved_search)
        await self.session.commit()
        await self.session.refresh(saved_search)
        return saved_search

    async def get_by_id(
        self,
        saved_search_id: str,
        org_id: str,
    ) -> Optional[SavedSearch]:
        """Get a saved search by ID."""
        return (await self.session.execute(
            select(SavedSearch).where(
                and_(
                    SavedSearch.id == saved_search_id,
                    SavedSearch.org_id == org_id,
                    SavedSearch.is_deleted == False,  # noqa: E712
                )
            )
        )).scalar_one_or_none()

    async def get_by_name(
        self,
        name: str,
        user_id: str,
        org_id: str,
    ) -> Optional[SavedSearch]:
        """Get a saved search by name for a user."""
        return (await self.session.execute(
            select(SavedSearch).where(
                and_(
                    SavedSearch.name == name,
                    SavedSearch.created_by_id == user_id,
                    SavedSearch.org_id == org_id,
                    SavedSearch.is_deleted == False,  # noqa: E712
                )
            )
        )).scalar_one_or_none()

    async def list_for_user(
        self,
        user_id: str,
        org_id: str,
        include_shared: bool = True,
    ) -> List[SavedSearch]:
        """List saved searches for a user."""
        conditions = [
            SavedSearch.org_id == org_id,
            SavedSearch.is_deleted == False,  # noqa: E712
        ]

        if include_shared:
            conditions.append(
                or_(
                    SavedSearch.created_by_id == user_id,
                    SavedSearch.shared_with_org == True,  # noqa: E712
                )
            )
        else:
            conditions.append(SavedSearch.created_by_id == user_id)

        results = (await self.session.execute(
            select(SavedSearch)
            .where(and_(*conditions))
            .order_by(
                # Handle NULL values for last_used_at
                SavedSearch.last_used_at.is_(None).asc(),
                desc(SavedSearch.last_used_at),
                desc(SavedSearch.created_at)
            )
        )).scalars().all()

        return list(results)

    async def update(
        self,
        saved_search_id: str,
        org_id: str,
        data: SavedSearchUpdate,
    ) -> Optional[SavedSearch]:
        """Update a saved search."""
        saved_search = await self.get_by_id(saved_search_id, org_id)
        if not saved_search:
            return None

        update_data = data.model_dump(exclude_unset=True)

        for field, value in update_data.items():
            if field == "filters" and value is not None:
                saved_search.filters_json = value.model_dump() if hasattr(value, 'model_dump') else value
            elif field == "search_type" and value is not None:
                saved_search.search_type = value.value if isinstance(value, SearchType) else value
            elif hasattr(saved_search, field):
                setattr(saved_search, field, value)

        # FIX: Use await for async session commit and refresh
        # The session.flush() is replaced by commit() to persist changes
        await self.session.commit()
        await self.session.refresh(saved_search)
        return saved_search

    async def delete(
        self,
        saved_search_id: str,
        user_id: str,
        org_id: str,
    ) -> bool:
        """Soft delete a saved search."""
        saved_search = await self.get_by_id(saved_search_id, org_id)
        if not saved_search:
            return False

        saved_search.soft_delete(user_id)
        await self.session.commit()
        return True

    async def increment_usage(
        self,
        saved_search_id: str,
        org_id: str,
    ) -> Optional[SavedSearch]:
        """Increment usage count for a saved search."""
        saved_search = await self.get_by_id(saved_search_id, org_id)
        if not saved_search:
            return None

        saved_search.increment_usage()
        await self.session.commit()
        await self.session.refresh(saved_search)
        return saved_search
