"""
Repository layer for the templates module.

Provides data access for templates, versions, and categories.
"""

from datetime import datetime
from typing import List, Optional, Tuple, Protocol

from sqlalchemy import and_, or_, desc, asc, func, select, update
from sqlalchemy.orm import joinedload
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.templates.models import (
    Template,
    TemplateVersion,
    TemplateCategory,
)
from app.features.templates.schemas import (
    TemplateListRequest,
    SortByEnum,
    SortOrderEnum,
)


class ITemplateRepository(Protocol):
    """Protocol for template repository."""

    async def create(self, template: Template) -> Template:
        """Create a new template."""
        ...

    async def get_by_id(
        self, template_id: str, org_id: str, include_deleted: bool = False
    ) -> Optional[Template]:
        """Get a template by ID."""
        ...

    async def get_by_name(self, name: str, org_id: str) -> Optional[Template]:
        """Get a template by name within an organization."""
        ...

    async def list(
        self, org_id: str, filters: TemplateListRequest
    ) -> Tuple[List[Template], int]:
        """List templates with pagination and filtering."""
        ...

    async def list_public(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        category_id: Optional[str] = None,
    ) -> Tuple[List[Template], int]:
        """List public templates from library."""
        ...

    async def update(self, template: Template) -> Template:
        """Update a template."""
        ...

    async def soft_delete(self, template_id: str, org_id: str, user_id: str) -> bool:
        """Soft delete a template."""
        ...

    async def bulk_soft_delete(
        self, template_ids: List[str], org_id: str, user_id: str
    ) -> int:
        """Bulk soft delete templates."""
        ...

    async def count(self, org_id: str) -> int:
        """Count templates for an organization."""
        ...


class TemplateRepository:
    """Repository for template data access."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, template: Template) -> Template:
        """Create a new template."""
        self.session.add(template)
        await self.session.commit()
        await self.session.refresh(template)
        return template

    async def get_by_id(
        self, template_id: str, org_id: str, include_deleted: bool = False
    ) -> Optional[Template]:
        """Get a template by ID."""
        conditions = [
            Template.id == template_id,
            Template.org_id == org_id,
        ]
        if not include_deleted:
            conditions.append(Template.is_deleted == False)

        result = await self.session.execute(
            select(Template)
            .options(joinedload(Template.category))
            .where(and_(*conditions))
        )
        return result.scalars().first()

    async def get_by_name(self, name: str, org_id: str) -> Optional[Template]:
        """Get a template by name within an organization."""
        result = await self.session.execute(
            select(Template).where(
                and_(
                    Template.name == name,
                    Template.org_id == org_id,
                    Template.is_deleted == False,
                )
            )
        )
        return result.scalars().first()

    async def list(
        self, org_id: str, filters: TemplateListRequest
    ) -> Tuple[List[Template], int]:
        """List templates with pagination and filtering."""
        conditions = [
            Template.org_id == org_id,
            Template.is_deleted == False,
        ]

        # Apply filters
        if filters.category_id:
            conditions.append(Template.category_id == filters.category_id)

        if filters.is_public is not None:
            conditions.append(Template.is_public == filters.is_public)

        if filters.created_by_id:
            conditions.append(Template.created_by_id == filters.created_by_id)

        if filters.search:
            search_term = f"%{filters.search}%"
            conditions.append(
                or_(
                    Template.name.ilike(search_term),
                    Template.content.ilike(search_term),
                    Template.description.ilike(search_term),
                )
            )

        # Build base query
        query = select(Template).where(and_(*conditions))

        # Apply tag filter (JSON containment)
        if filters.tags:
            # For SQLite/PostgreSQL JSON array containment
            for tag in filters.tags:
                query = query.where(Template.tags.contains([tag]))

        # Get total count
        count_query = select(func.count()).select_from(query.subquery())
        total = (await self.session.execute(count_query)).scalar() or 0

        # Apply sorting
        sort_column = {
            SortByEnum.NAME: Template.name,
            SortByEnum.CREATED_AT: Template.created_at,
            SortByEnum.UPDATED_AT: Template.updated_at,
        }.get(filters.sort_by, Template.created_at)

        if filters.sort_order == SortOrderEnum.DESC:
            query = query.order_by(desc(sort_column))
        else:
            query = query.order_by(asc(sort_column))

        # Apply pagination
        offset = (filters.page - 1) * filters.page_size
        result = await self.session.execute(
            query.options(joinedload(Template.category))
            .offset(offset)
            .limit(filters.page_size)
        )
        templates = result.scalars().all()

        return list(templates), total

    async def list_public(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        category_id: Optional[str] = None,
    ) -> Tuple[List[Template], int]:
        """List public templates from library."""
        conditions = [
            Template.is_public == True,
            Template.is_deleted == False,
        ]

        if search:
            search_term = f"%{search}%"
            conditions.append(
                or_(
                    Template.name.ilike(search_term),
                    Template.content.ilike(search_term),
                    Template.description.ilike(search_term),
                )
            )

        if category_id:
            conditions.append(Template.category_id == category_id)

        query = select(Template).where(and_(*conditions))

        # Get total count
        count_query = select(func.count()).select_from(query.subquery())
        total = (await self.session.execute(count_query)).scalar() or 0

        offset = (page - 1) * page_size
        result = await self.session.execute(
            query.order_by(desc(Template.created_at))
            .offset(offset)
            .limit(page_size)
        )
        templates = result.scalars().all()

        return list(templates), total

    async def update(self, template: Template) -> Template:
        """Update a template."""
        await self.session.commit()
        await self.session.refresh(template)
        return template

    async def soft_delete(self, template_id: str, org_id: str, user_id: str) -> bool:
        """Soft delete a template."""
        template = await self.get_by_id(template_id, org_id)
        if not template:
            return False

        template.soft_delete(user_id)
        await self.session.commit()
        return True

    async def bulk_soft_delete(
        self, template_ids: List[str], org_id: str, user_id: str
    ) -> int:
        """Bulk soft delete templates."""
        now = datetime.utcnow()
        stmt = (
            update(Template)
            .where(
                and_(
                    Template.id.in_(template_ids),
                    Template.org_id == org_id,
                    Template.is_deleted == False,
                )
            )
            .values(
                is_deleted=True,
                deleted_at=now,
                deleted_by_id=user_id,
            )
        )
        result = await self.session.execute(stmt)
        await self.session.commit()
        return result.rowcount

    async def count(self, org_id: str) -> int:
        """Count templates for an organization."""
        result = await self.session.execute(
            select(func.count()).select_from(Template).where(
                and_(
                    Template.org_id == org_id,
                    Template.is_deleted == False,
                )
            )
        )
        return result.scalar() or 0


class ITemplateVersionRepository(Protocol):
    """Protocol for template version repository."""

    async def create(self, version: TemplateVersion) -> TemplateVersion:
        """Create a new version."""
        ...

    async def get_versions(
        self, template_id: str, org_id: str
    ) -> List[TemplateVersion]:
        """Get all versions for a template."""
        ...

    async def get_version(
        self, template_id: str, version_number: int, org_id: str
    ) -> Optional[TemplateVersion]:
        """Get a specific version."""
        ...

    async def get_latest_version_number(self, template_id: str, org_id: str) -> int:
        """Get the latest version number for a template."""
        ...


class TemplateVersionRepository:
    """Repository for template version data access."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, version: TemplateVersion) -> TemplateVersion:
        """Create a new version."""
        self.session.add(version)
        await self.session.commit()
        await self.session.refresh(version)
        return version

    async def get_versions(
        self, template_id: str, org_id: str
    ) -> List[TemplateVersion]:
        """Get all versions for a template."""
        result = await self.session.execute(
            select(TemplateVersion)
            .where(
                and_(
                    TemplateVersion.template_id == template_id,
                    TemplateVersion.org_id == org_id,
                )
            )
            .order_by(desc(TemplateVersion.version_number))
        )
        return list(result.scalars().all())

    async def get_version(
        self, template_id: str, version_number: int, org_id: str
    ) -> Optional[TemplateVersion]:
        """Get a specific version."""
        result = await self.session.execute(
            select(TemplateVersion).where(
                and_(
                    TemplateVersion.template_id == template_id,
                    TemplateVersion.version_number == version_number,
                    TemplateVersion.org_id == org_id,
                )
            )
        )
        return result.scalars().first()

    async def get_latest_version_number(self, template_id: str, org_id: str) -> int:
        """Get the latest version number for a template."""
        result = await self.session.execute(
            select(func.max(TemplateVersion.version_number)).where(
                and_(
                    TemplateVersion.template_id == template_id,
                    TemplateVersion.org_id == org_id,
                )
            )
        )
        return result.scalar() or 0


class ITemplateCategoryRepository(Protocol):
    """Protocol for template category repository."""

    async def create(self, category: TemplateCategory) -> TemplateCategory:
        """Create a new category."""
        ...

    async def get_by_id(
        self, category_id: str, org_id: str
    ) -> Optional[TemplateCategory]:
        """Get a category by ID."""
        ...

    async def get_by_name(self, name: str, org_id: str) -> Optional[TemplateCategory]:
        """Get a category by name."""
        ...

    async def list(self, org_id: str) -> List[TemplateCategory]:
        """List all categories for an organization."""
        ...

    async def update(self, category: TemplateCategory) -> TemplateCategory:
        """Update a category."""
        ...

    async def soft_delete(self, category_id: str, org_id: str, user_id: str) -> bool:
        """Soft delete a category."""
        ...

    async def count_templates(self, category_id: str, org_id: str) -> int:
        """Count templates in a category."""
        ...


class TemplateCategoryRepository:
    """Repository for template category data access."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, category: TemplateCategory) -> TemplateCategory:
        """Create a new category."""
        self.session.add(category)
        await self.session.commit()
        await self.session.refresh(category)
        return category

    async def get_by_id(
        self, category_id: str, org_id: str, include_deleted: bool = False
    ) -> Optional[TemplateCategory]:
        """Get a category by ID."""
        conditions = [
            TemplateCategory.id == category_id,
            TemplateCategory.org_id == org_id,
        ]
        if not include_deleted:
            conditions.append(TemplateCategory.is_deleted == False)

        result = await self.session.execute(
            select(TemplateCategory).where(and_(*conditions))
        )
        return result.scalars().first()

    async def get_by_name(self, name: str, org_id: str) -> Optional[TemplateCategory]:
        """Get a category by name."""
        result = await self.session.execute(
            select(TemplateCategory).where(
                and_(
                    TemplateCategory.name == name,
                    TemplateCategory.org_id == org_id,
                    TemplateCategory.is_deleted == False,
                )
            )
        )
        return result.scalars().first()

    async def list(self, org_id: str) -> List[TemplateCategory]:
        """List all categories for an organization."""
        result = await self.session.execute(
            select(TemplateCategory)
            .where(
                and_(
                    TemplateCategory.org_id == org_id,
                    TemplateCategory.is_deleted == False,
                )
            )
            .order_by(asc(TemplateCategory.sort_order), asc(TemplateCategory.name))
        )
        return list(result.scalars().all())

    async def update(self, category: TemplateCategory) -> TemplateCategory:
        """Update a category."""
        await self.session.commit()
        await self.session.refresh(category)
        return category

    async def soft_delete(self, category_id: str, org_id: str, user_id: str) -> bool:
        """Soft delete a category."""
        category = await self.get_by_id(category_id, org_id)
        if not category:
            return False

        category.soft_delete(user_id)
        await self.session.commit()
        return True

    async def count_templates(self, category_id: str, org_id: str) -> int:
        """Count templates in a category."""
        result = await self.session.execute(
            select(func.count()).select_from(Template).where(
                and_(
                    Template.category_id == category_id,
                    Template.org_id == org_id,
                    Template.is_deleted == False,
                )
            )
        )
        return result.scalar() or 0
