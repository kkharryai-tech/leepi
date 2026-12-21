"""
Integration tests for notification router (API endpoints).
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from fastapi import FastAPI

from app.integrations.notifications.router import router, get_notification_service, get_current_user_id
from app.integrations.notifications.service import NotificationService
from app.integrations.notifications.models import Notification, NotificationType, NotificationPriority
from app.integrations.notifications.schemas import UnreadCountResponse
from app.platform.utils.pagination import PaginationParams


@pytest.fixture
def sample_user_id():
    """Sample user ID for tests."""
    return str(uuid4())


@pytest.fixture
def mock_service():
    """Create a mock notification service."""
    service = AsyncMock(spec=NotificationService)
    return service


@pytest.fixture
def app(mock_service, sample_user_id):
    """Create test FastAPI application."""
    app = FastAPI()
    app.include_router(router)

    # Override dependencies
    app.dependency_overrides[get_notification_service] = lambda: mock_service
    app.dependency_overrides[get_current_user_id] = lambda: sample_user_id

    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)


class TestListNotifications:
    """Tests for GET /api/v1/notifications endpoint."""

    def test_list_notifications_success(self, client, mock_service, sample_user_id):
        """Test listing notifications successfully."""
        notifications = [
            Notification(
                id=str(uuid4()),
                user_id=sample_user_id,
                type=NotificationType.WELCOME.value,
                title="Welcome!",
                message="Welcome to Leepi.ai",
                data={},
                priority=NotificationPriority.NORMAL.value,
                is_read=False,
                created_at=datetime.utcnow(),
            ),
        ]

        mock_service.list_notifications.return_value = (notifications, 1)
        mock_service.get_unread_count.return_value = UnreadCountResponse(
            unread_count=1, by_type={}
        )

        response = client.get("/api/v1/notifications")

        assert response.status_code == 200
        data = response.json()
        assert len(data["notifications"]) == 1
        assert data["total"] == 1
        assert data["unread_count"] == 1

    def test_list_notifications_with_pagination(self, client, mock_service):
        """Test listing notifications with pagination."""
        mock_service.list_notifications.return_value = ([], 0)
        mock_service.get_unread_count.return_value = UnreadCountResponse(
            unread_count=0, by_type={}
        )

        response = client.get("/api/v1/notifications?page=2&per_page=10")

        assert response.status_code == 200
        data = response.json()
        assert data["page"] == 2
        assert data["per_page"] == 10

    def test_list_notifications_filter_by_read_status(self, client, mock_service):
        """Test listing notifications filtered by read status."""
        mock_service.list_notifications.return_value = ([], 0)
        mock_service.get_unread_count.return_value = UnreadCountResponse(
            unread_count=0, by_type={}
        )

        response = client.get("/api/v1/notifications?is_read=false")

        assert response.status_code == 200
        mock_service.list_notifications.assert_called_once()
        call_kwargs = mock_service.list_notifications.call_args[1]
        assert call_kwargs["is_read"] is False

    def test_list_notifications_filter_by_type(self, client, mock_service):
        """Test listing notifications filtered by type."""
        mock_service.list_notifications.return_value = ([], 0)
        mock_service.get_unread_count.return_value = UnreadCountResponse(
            unread_count=0, by_type={}
        )

        response = client.get("/api/v1/notifications?notification_type=welcome")

        assert response.status_code == 200
        call_kwargs = mock_service.list_notifications.call_args[1]
        assert call_kwargs["notification_type"] == "welcome"


class TestGetUnreadCount:
    """Tests for GET /api/v1/notifications/unread-count endpoint."""

    def test_get_unread_count_success(self, client, mock_service):
        """Test getting unread count successfully."""
        mock_service.get_unread_count.return_value = UnreadCountResponse(
            unread_count=5,
            by_type={
                "welcome": 2,
                "invitation_received": 3,
            },
        )

        response = client.get("/api/v1/notifications/unread-count")

        assert response.status_code == 200
        data = response.json()
        assert data["unread_count"] == 5
        assert data["by_type"]["welcome"] == 2
        assert data["by_type"]["invitation_received"] == 3

    def test_get_unread_count_zero(self, client, mock_service):
        """Test getting unread count when zero."""
        mock_service.get_unread_count.return_value = UnreadCountResponse(
            unread_count=0, by_type={}
        )

        response = client.get("/api/v1/notifications/unread-count")

        assert response.status_code == 200
        data = response.json()
        assert data["unread_count"] == 0


class TestGetNotification:
    """Tests for GET /api/v1/notifications/{notification_id} endpoint."""

    def test_get_notification_success(self, client, mock_service, sample_user_id):
        """Test getting a notification successfully."""
        notification_id = str(uuid4())
        mock_service.get_notification.return_value = Notification(
            id=notification_id,
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Welcome!",
            message="Welcome to Leepi.ai",
            data={},
            priority=NotificationPriority.NORMAL.value,
            is_read=False,
            created_at=datetime.utcnow(),
        )

        response = client.get(f"/api/v1/notifications/{notification_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == notification_id
        assert data["title"] == "Welcome!"

    def test_get_notification_not_found(self, client, mock_service):
        """Test getting a non-existent notification."""
        from app.platform.exceptions import NotFoundError

        mock_service.get_notification.side_effect = NotFoundError(
            "Notification", "non-existent"
        )

        response = client.get("/api/v1/notifications/non-existent")

        assert response.status_code == 404


class TestMarkAsRead:
    """Tests for PATCH /api/v1/notifications/{notification_id}/read endpoint."""

    def test_mark_as_read_success(self, client, mock_service, sample_user_id):
        """Test marking a notification as read."""
        notification_id = str(uuid4())
        mock_service.mark_as_read.return_value = Notification(
            id=notification_id,
            user_id=sample_user_id,
            type=NotificationType.WELCOME.value,
            title="Welcome!",
            message="Welcome to Leepi.ai",
            data={},
            priority=NotificationPriority.NORMAL.value,
            is_read=True,
            read_at=datetime.utcnow(),
            created_at=datetime.utcnow(),
        )

        response = client.patch(f"/api/v1/notifications/{notification_id}/read")

        assert response.status_code == 200
        data = response.json()
        assert data["is_read"] is True

    def test_mark_as_read_not_found(self, client, mock_service):
        """Test marking non-existent notification as read."""
        from app.platform.exceptions import NotFoundError

        mock_service.mark_as_read.side_effect = NotFoundError(
            "Notification", "non-existent"
        )

        response = client.patch("/api/v1/notifications/non-existent/read")

        assert response.status_code == 404


class TestMarkManyAsRead:
    """Tests for POST /api/v1/notifications/mark-read endpoint."""

    def test_mark_many_as_read_success(self, client, mock_service):
        """Test marking multiple notifications as read."""
        notification_ids = [str(uuid4()) for _ in range(3)]
        mock_service.mark_many_as_read.return_value = 3

        response = client.post(
            "/api/v1/notifications/mark-read",
            json={"notification_ids": notification_ids},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["marked_count"] == 3
        assert data["notification_ids"] == notification_ids

    def test_mark_many_as_read_empty_list(self, client, mock_service):
        """Test marking empty list fails validation."""
        response = client.post(
            "/api/v1/notifications/mark-read",
            json={"notification_ids": []},
        )

        assert response.status_code == 422  # Validation error


class TestMarkAllAsRead:
    """Tests for POST /api/v1/notifications/mark-all-read endpoint."""

    def test_mark_all_as_read_success(self, client, mock_service):
        """Test marking all notifications as read."""
        mock_service.mark_all_as_read.return_value = 10

        response = client.post("/api/v1/notifications/mark-all-read")

        assert response.status_code == 200
        data = response.json()
        assert data["marked_count"] == 10

    def test_mark_all_as_read_no_notifications(self, client, mock_service):
        """Test marking all when no notifications exist."""
        mock_service.mark_all_as_read.return_value = 0

        response = client.post("/api/v1/notifications/mark-all-read")

        assert response.status_code == 200
        data = response.json()
        assert data["marked_count"] == 0


class TestDeleteNotification:
    """Tests for DELETE /api/v1/notifications/{notification_id} endpoint."""

    def test_delete_notification_success(self, client, mock_service):
        """Test deleting a notification."""
        notification_id = str(uuid4())

        response = client.delete(f"/api/v1/notifications/{notification_id}")

        assert response.status_code == 204
        mock_service.delete_notification.assert_called_once()

    def test_delete_notification_not_found(self, client, mock_service):
        """Test deleting non-existent notification."""
        from app.platform.exceptions import NotFoundError

        mock_service.delete_notification.side_effect = NotFoundError(
            "Notification", "non-existent"
        )

        response = client.delete("/api/v1/notifications/non-existent")

        assert response.status_code == 404
