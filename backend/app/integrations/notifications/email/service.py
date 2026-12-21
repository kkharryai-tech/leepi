"""
Email service for sending notifications.

Provides an abstraction over email providers (SendGrid, SES, SMTP)
with template support for various notification types.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Protocol
from enum import Enum
import structlog

from app.integrations.notifications.email.templates import (
    render_invitation_email,
    render_member_removed_email,
    render_ownership_transfer_email,
    render_welcome_email,
    render_role_changed_email,
    render_folder_shared_email,
    render_folder_access_changed_email,
    render_folder_access_revoked_email,
)

logger = structlog.get_logger(__name__)


class EmailProvider(str, Enum):
    """Supported email providers."""

    SENDGRID = "sendgrid"
    SES = "ses"
    SMTP = "smtp"
    CONSOLE = "console"  # For development


@dataclass
class EmailConfig:
    """Email service configuration."""

    provider: EmailProvider = EmailProvider.CONSOLE
    api_key: Optional[str] = None
    from_email: str = "noreply@leepi.ai"
    from_name: str = "Leepi.ai"
    reply_to: Optional[str] = None

    # Provider-specific
    sendgrid_api_key: Optional[str] = None
    aws_region: Optional[str] = None
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_username: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_use_tls: bool = True


@dataclass
class EmailMessage:
    """Email message structure."""

    to: str
    subject: str
    html_body: str
    text_body: Optional[str] = None
    reply_to: Optional[str] = None
    cc: Optional[List[str]] = None
    bcc: Optional[List[str]] = None
    headers: Optional[Dict[str, str]] = None
    attachments: Optional[List[Dict[str, Any]]] = None


class IEmailService(Protocol):
    """Protocol defining the email service interface."""

    async def send(self, message: EmailMessage) -> bool:
        """Send an email message."""
        ...

    async def send_invitation(
        self,
        to_email: str,
        org_name: str,
        inviter_name: Optional[str],
        role: str,
        accept_url: str,
        expires_at: Optional[str] = None,
    ) -> bool:
        """Send an invitation email."""
        ...

    async def send_member_removed(
        self,
        to_email: str,
        org_name: str,
    ) -> bool:
        """Send a member removed notification email."""
        ...

    async def send_ownership_transfer(
        self,
        to_email: str,
        org_name: str,
        is_new_owner: bool,
        other_party_name: Optional[str] = None,
    ) -> bool:
        """Send an ownership transfer email."""
        ...

    async def send_welcome(
        self,
        to_email: str,
        user_name: Optional[str],
        org_name: str,
    ) -> bool:
        """Send a welcome email."""
        ...


class EmailService:
    """
    Email service for sending notifications.

    Supports multiple providers with a unified interface.
    """

    def __init__(self, config: Optional[EmailConfig] = None):
        """Initialize the email service."""
        self.config = config or EmailConfig()
        self.logger = structlog.get_logger(__name__)

    async def send(self, message: EmailMessage) -> bool:
        """
        Send an email message.

        Routes to the appropriate provider based on configuration.
        """
        try:
            if self.config.provider == EmailProvider.CONSOLE:
                return await self._send_console(message)
            elif self.config.provider == EmailProvider.SENDGRID:
                return await self._send_sendgrid(message)
            elif self.config.provider == EmailProvider.SES:
                return await self._send_ses(message)
            elif self.config.provider == EmailProvider.SMTP:
                return await self._send_smtp(message)
            else:
                self.logger.error("Unknown email provider", provider=self.config.provider)
                return False
        except Exception as e:
            self.logger.exception("Failed to send email", to=message.to, error=str(e))
            return False

    async def _send_console(self, message: EmailMessage) -> bool:
        """Log email to console (development mode)."""
        self.logger.info(
            "Email (console mode)",
            to=message.to,
            subject=message.subject,
            body_preview=message.text_body[:200] if message.text_body else message.html_body[:200],
        )
        print("\n" + "=" * 60)
        print(f"TO: {message.to}")
        print(f"SUBJECT: {message.subject}")
        print("-" * 60)
        print(message.text_body or message.html_body)
        print("=" * 60 + "\n")
        return True

    async def _send_sendgrid(self, message: EmailMessage) -> bool:
        """Send email via SendGrid."""
        try:
            from sendgrid import SendGridAPIClient
            from sendgrid.helpers.mail import Mail, Email, To, Content

            sg = SendGridAPIClient(self.config.sendgrid_api_key or self.config.api_key)

            mail = Mail(
                from_email=Email(self.config.from_email, self.config.from_name),
                to_emails=To(message.to),
                subject=message.subject,
            )

            if message.html_body:
                mail.add_content(Content("text/html", message.html_body))
            if message.text_body:
                mail.add_content(Content("text/plain", message.text_body))

            response = sg.send(mail)
            success = response.status_code in (200, 201, 202)

            self.logger.info(
                "SendGrid email sent",
                to=message.to,
                status_code=response.status_code,
                success=success,
            )
            return success
        except ImportError:
            self.logger.error("SendGrid package not installed")
            return False
        except Exception as e:
            self.logger.exception("SendGrid error", error=str(e))
            return False

    async def _send_ses(self, message: EmailMessage) -> bool:
        """Send email via AWS SES."""
        try:
            import boto3

            client = boto3.client("ses", region_name=self.config.aws_region)

            response = client.send_email(
                Source=f"{self.config.from_name} <{self.config.from_email}>",
                Destination={"ToAddresses": [message.to]},
                Message={
                    "Subject": {"Data": message.subject, "Charset": "UTF-8"},
                    "Body": {
                        "Html": {"Data": message.html_body, "Charset": "UTF-8"},
                        "Text": {
                            "Data": message.text_body or "",
                            "Charset": "UTF-8",
                        },
                    },
                },
            )

            message_id = response.get("MessageId")
            self.logger.info(
                "SES email sent",
                to=message.to,
                message_id=message_id,
            )
            return True
        except ImportError:
            self.logger.error("boto3 package not installed")
            return False
        except Exception as e:
            self.logger.exception("SES error", error=str(e))
            return False

    async def _send_smtp(self, message: EmailMessage) -> bool:
        """Send email via SMTP."""
        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart("alternative")
            msg["Subject"] = message.subject
            msg["From"] = f"{self.config.from_name} <{self.config.from_email}>"
            msg["To"] = message.to

            if message.text_body:
                msg.attach(MIMEText(message.text_body, "plain"))
            if message.html_body:
                msg.attach(MIMEText(message.html_body, "html"))

            with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port) as server:
                if self.config.smtp_use_tls:
                    server.starttls()
                if self.config.smtp_username and self.config.smtp_password:
                    server.login(self.config.smtp_username, self.config.smtp_password)
                server.send_message(msg)

            self.logger.info("SMTP email sent", to=message.to)
            return True
        except Exception as e:
            self.logger.exception("SMTP error", error=str(e))
            return False

    # ============== Convenience Methods ==============

    async def send_invitation(
        self,
        to_email: str,
        org_name: str,
        inviter_name: Optional[str],
        role: str,
        accept_url: str,
        expires_at: Optional[str] = None,
    ) -> bool:
        """Send an invitation email."""
        html_body, text_body = render_invitation_email(
            org_name=org_name,
            inviter_name=inviter_name,
            role=role,
            accept_url=accept_url,
            expires_at=expires_at,
        )

        inviter_text = f" from {inviter_name}" if inviter_name else ""
        subject = f"You're invited to join {org_name}{inviter_text}"

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=subject,
                html_body=html_body,
                text_body=text_body,
            )
        )

    async def send_member_removed(
        self,
        to_email: str,
        org_name: str,
    ) -> bool:
        """Send a member removed notification email."""
        html_body, text_body = render_member_removed_email(org_name=org_name)

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=f"You've been removed from {org_name}",
                html_body=html_body,
                text_body=text_body,
            )
        )

    async def send_ownership_transfer(
        self,
        to_email: str,
        org_name: str,
        is_new_owner: bool,
        other_party_name: Optional[str] = None,
    ) -> bool:
        """Send an ownership transfer email."""
        html_body, text_body = render_ownership_transfer_email(
            org_name=org_name,
            is_new_owner=is_new_owner,
            other_party_name=other_party_name,
        )

        if is_new_owner:
            subject = f"You are now the owner of {org_name}"
        else:
            subject = f"Ownership of {org_name} has been transferred"

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=subject,
                html_body=html_body,
                text_body=text_body,
            )
        )

    async def send_welcome(
        self,
        to_email: str,
        user_name: Optional[str],
        org_name: str,
    ) -> bool:
        """Send a welcome email."""
        html_body, text_body = render_welcome_email(
            user_name=user_name,
            org_name=org_name,
        )

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=f"Welcome to {org_name}!",
                html_body=html_body,
                text_body=text_body,
            )
        )

    async def send_role_changed(
        self,
        to_email: str,
        org_name: str,
        old_role: str,
        new_role: str,
    ) -> bool:
        """Send a role changed email."""
        html_body, text_body = render_role_changed_email(
            org_name=org_name,
            old_role=old_role,
            new_role=new_role,
        )

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=f"Your role in {org_name} has been updated",
                html_body=html_body,
                text_body=text_body,
            )
        )

    # ============== Folder Sharing Emails ==============

    async def send_folder_shared(
        self,
        to_email: str,
        folder_name: str,
        shared_by_name: Optional[str],
        permission: str,
        folder_url: Optional[str] = None,
    ) -> bool:
        """Send a folder shared notification email."""
        html_body, text_body = render_folder_shared_email(
            folder_name=folder_name,
            shared_by_name=shared_by_name,
            permission=permission,
            folder_url=folder_url,
        )

        sharer_text = f" by {shared_by_name}" if shared_by_name else ""
        subject = f"'{folder_name}' was shared with you{sharer_text}"

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=subject,
                html_body=html_body,
                text_body=text_body,
            )
        )

    async def send_folder_access_changed(
        self,
        to_email: str,
        folder_name: str,
        old_permission: str,
        new_permission: str,
        changed_by_name: Optional[str] = None,
    ) -> bool:
        """Send a folder access changed notification email."""
        html_body, text_body = render_folder_access_changed_email(
            folder_name=folder_name,
            old_permission=old_permission,
            new_permission=new_permission,
            changed_by_name=changed_by_name,
        )

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=f"Your access to '{folder_name}' has been updated",
                html_body=html_body,
                text_body=text_body,
            )
        )

    async def send_folder_access_revoked(
        self,
        to_email: str,
        folder_name: str,
        revoked_by_name: Optional[str] = None,
    ) -> bool:
        """Send a folder access revoked notification email."""
        html_body, text_body = render_folder_access_revoked_email(
            folder_name=folder_name,
            revoked_by_name=revoked_by_name,
        )

        return await self.send(
            EmailMessage(
                to=to_email,
                subject=f"Your access to '{folder_name}' has been revoked",
                html_body=html_body,
                text_body=text_body,
            )
        )
