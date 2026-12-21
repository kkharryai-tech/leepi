"""
Tests for email service and templates.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.integrations.notifications.email.service import (
    EmailService,
    EmailConfig,
    EmailProvider,
    EmailMessage,
)
from app.integrations.notifications.email.templates import (
    render_invitation_email,
    render_member_removed_email,
    render_ownership_transfer_email,
    render_welcome_email,
    render_role_changed_email,
)


class TestEmailService:
    """Tests for EmailService class."""

    @pytest.fixture
    def console_service(self):
        """Create a console email service."""
        config = EmailConfig(provider=EmailProvider.CONSOLE)
        return EmailService(config=config)

    @pytest.mark.asyncio
    async def test_send_console_mode(self, console_service, capsys):
        """Test sending email in console mode."""
        message = EmailMessage(
            to="test@example.com",
            subject="Test Subject",
            html_body="<p>Test Body</p>",
            text_body="Test Body",
        )

        result = await console_service.send(message)

        assert result is True
        captured = capsys.readouterr()
        assert "test@example.com" in captured.out
        assert "Test Subject" in captured.out

    @pytest.mark.asyncio
    async def test_send_invitation(self, console_service, capsys):
        """Test sending invitation email."""
        result = await console_service.send_invitation(
            to_email="invite@example.com",
            org_name="Test Org",
            inviter_name="John Doe",
            role="member",
            accept_url="https://app.example.com/invite/abc123",
            expires_at="2024-12-31",
        )

        assert result is True
        captured = capsys.readouterr()
        assert "invite@example.com" in captured.out
        assert "Test Org" in captured.out

    @pytest.mark.asyncio
    async def test_send_member_removed(self, console_service, capsys):
        """Test sending member removed email."""
        result = await console_service.send_member_removed(
            to_email="removed@example.com",
            org_name="Test Org",
        )

        assert result is True
        captured = capsys.readouterr()
        assert "removed@example.com" in captured.out

    @pytest.mark.asyncio
    async def test_send_ownership_transfer_new_owner(self, console_service, capsys):
        """Test sending ownership transfer email to new owner."""
        result = await console_service.send_ownership_transfer(
            to_email="newowner@example.com",
            org_name="Test Org",
            is_new_owner=True,
            other_party_name="Old Owner",
        )

        assert result is True
        captured = capsys.readouterr()
        assert "newowner@example.com" in captured.out

    @pytest.mark.asyncio
    async def test_send_ownership_transfer_old_owner(self, console_service, capsys):
        """Test sending ownership transfer email to old owner."""
        result = await console_service.send_ownership_transfer(
            to_email="oldowner@example.com",
            org_name="Test Org",
            is_new_owner=False,
            other_party_name="New Owner",
        )

        assert result is True
        captured = capsys.readouterr()
        assert "oldowner@example.com" in captured.out

    @pytest.mark.asyncio
    async def test_send_welcome(self, console_service, capsys):
        """Test sending welcome email."""
        result = await console_service.send_welcome(
            to_email="welcome@example.com",
            user_name="John Doe",
            org_name="Test Org",
        )

        assert result is True
        captured = capsys.readouterr()
        assert "welcome@example.com" in captured.out

    @pytest.mark.asyncio
    async def test_send_role_changed(self, console_service, capsys):
        """Test sending role changed email."""
        result = await console_service.send_role_changed(
            to_email="user@example.com",
            org_name="Test Org",
            old_role="member",
            new_role="admin",
        )

        assert result is True
        captured = capsys.readouterr()
        assert "user@example.com" in captured.out


class TestEmailTemplates:
    """Tests for email templates."""

    def test_render_invitation_email(self):
        """Test rendering invitation email template."""
        html, text = render_invitation_email(
            org_name="Test Org",
            inviter_name="John Doe",
            role="admin",
            accept_url="https://example.com/accept",
            expires_at="2024-12-31",
        )

        # HTML checks
        assert "Test Org" in html
        assert "John Doe" in html
        assert "admin" in html
        assert "https://example.com/accept" in html
        assert "2024-12-31" in html
        assert "<!DOCTYPE html>" in html

        # Text checks
        assert "Test Org" in text
        assert "John Doe" in text
        assert "admin" in text
        assert "https://example.com/accept" in text

    def test_render_invitation_email_without_inviter(self):
        """Test rendering invitation email without inviter name."""
        html, text = render_invitation_email(
            org_name="Test Org",
            inviter_name=None,
            role="member",
            accept_url="https://example.com/accept",
        )

        assert "Test Org" in html
        assert "You've been" in text or "invited" in text.lower()

    def test_render_member_removed_email(self):
        """Test rendering member removed email template."""
        html, text = render_member_removed_email(org_name="Test Org")

        assert "Test Org" in html
        assert "removed" in html.lower()
        assert "Test Org" in text
        assert "removed" in text.lower()

    def test_render_ownership_transfer_new_owner(self):
        """Test rendering ownership transfer email for new owner."""
        html, text = render_ownership_transfer_email(
            org_name="Test Org",
            is_new_owner=True,
            other_party_name="Previous Owner",
        )

        assert "Test Org" in html
        assert "owner" in html.lower()
        assert "full control" in html.lower() or "owner" in html.lower()

    def test_render_ownership_transfer_old_owner(self):
        """Test rendering ownership transfer email for old owner."""
        html, text = render_ownership_transfer_email(
            org_name="Test Org",
            is_new_owner=False,
            other_party_name="New Owner",
        )

        assert "Test Org" in html
        assert "transferred" in html.lower()

    def test_render_welcome_email(self):
        """Test rendering welcome email template."""
        html, text = render_welcome_email(
            user_name="John Doe",
            org_name="Test Org",
        )

        assert "Test Org" in html
        assert "Welcome" in html
        assert "John Doe" in html
        assert "Test Org" in text
        assert "Welcome" in text

    def test_render_welcome_email_without_name(self):
        """Test rendering welcome email without user name."""
        html, text = render_welcome_email(
            user_name=None,
            org_name="Test Org",
        )

        assert "Test Org" in html
        assert "Hi there" in text

    def test_render_role_changed_email(self):
        """Test rendering role changed email template."""
        html, text = render_role_changed_email(
            org_name="Test Org",
            old_role="member",
            new_role="admin",
        )

        assert "Test Org" in html
        assert "member" in html
        assert "admin" in html
        assert "member" in text
        assert "admin" in text

    def test_templates_have_dark_mode_support(self):
        """Test that templates include dark mode styles."""
        html, _ = render_invitation_email(
            org_name="Test",
            inviter_name=None,
            role="member",
            accept_url="https://example.com",
        )

        assert "prefers-color-scheme" in html
        assert "dark" in html

    def test_templates_have_unsubscribe_link(self):
        """Test that templates include unsubscribe link."""
        html, _ = render_invitation_email(
            org_name="Test",
            inviter_name=None,
            role="member",
            accept_url="https://example.com",
        )

        assert "unsubscribe" in html.lower()

    def test_templates_have_responsive_design(self):
        """Test that templates are responsive."""
        html, _ = render_invitation_email(
            org_name="Test",
            inviter_name=None,
            role="member",
            accept_url="https://example.com",
        )

        assert "max-width" in html
        assert "600px" in html  # Standard email width


class TestEmailProviders:
    """Tests for email provider configurations."""

    def test_sendgrid_config(self):
        """Test SendGrid configuration."""
        config = EmailConfig(
            provider=EmailProvider.SENDGRID,
            sendgrid_api_key="test-key",
            from_email="noreply@test.com",
        )

        assert config.provider == EmailProvider.SENDGRID
        assert config.sendgrid_api_key == "test-key"

    def test_ses_config(self):
        """Test SES configuration."""
        config = EmailConfig(
            provider=EmailProvider.SES,
            aws_region="us-east-1",
            from_email="noreply@test.com",
        )

        assert config.provider == EmailProvider.SES
        assert config.aws_region == "us-east-1"

    def test_smtp_config(self):
        """Test SMTP configuration."""
        config = EmailConfig(
            provider=EmailProvider.SMTP,
            smtp_host="smtp.example.com",
            smtp_port=587,
            smtp_username="user",
            smtp_password="pass",
            smtp_use_tls=True,
        )

        assert config.provider == EmailProvider.SMTP
        assert config.smtp_host == "smtp.example.com"
        assert config.smtp_port == 587

    def test_default_config(self):
        """Test default email configuration."""
        config = EmailConfig()

        assert config.provider == EmailProvider.CONSOLE
        assert config.from_email == "noreply@leepi.ai"
        assert config.from_name == "Leepi.ai"
