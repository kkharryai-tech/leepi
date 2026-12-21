"""
Invitation email templates.

Provides templates for invitation emails including HTML and plain text versions.
"""

from dataclasses import dataclass
from typing import Dict, Optional
from string import Template


@dataclass
class InvitationEmailContext:
    """Context data for invitation emails."""

    invitee_email: str
    organization_name: str
    inviter_name: str
    role: str
    invitation_link: str
    expires_at: str
    logo_url: Optional[str] = None
    custom_message: Optional[str] = None


# Plain text template
INVITATION_TEXT_TEMPLATE = Template("""
Hello,

You've been invited to join ${organization_name} on Leepi.ai!

${inviter_name} has invited you to join as a ${role}.

${custom_message_section}
Click the link below to accept your invitation:
${invitation_link}

This invitation will expire on ${expires_at}.

If you didn't expect this invitation, you can safely ignore this email.

Best regards,
The Leepi.ai Team
""")


# HTML template
INVITATION_HTML_TEMPLATE = Template("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>You're Invited to ${organization_name}</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #1F2937;
            max-width: 600px;
            margin: 0 auto;
            padding: 20px;
            background-color: #F3F4F6;
        }
        .container {
            background-color: #FFFFFF;
            border-radius: 8px;
            padding: 40px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        }
        .logo {
            text-align: center;
            margin-bottom: 30px;
        }
        .logo img {
            max-height: 50px;
        }
        h1 {
            color: #111827;
            font-size: 24px;
            margin-bottom: 20px;
        }
        .invite-details {
            background-color: #F9FAFB;
            border-radius: 6px;
            padding: 20px;
            margin: 20px 0;
        }
        .invite-details p {
            margin: 8px 0;
        }
        .invite-details strong {
            color: #374151;
        }
        .custom-message {
            background-color: #EFF6FF;
            border-left: 4px solid #3B82F6;
            padding: 15px;
            margin: 20px 0;
            font-style: italic;
        }
        .cta-button {
            display: inline-block;
            background-color: #3B82F6;
            color: #FFFFFF !important;
            text-decoration: none;
            padding: 14px 28px;
            border-radius: 6px;
            font-weight: 600;
            margin: 20px 0;
        }
        .cta-button:hover {
            background-color: #2563EB;
        }
        .expiry-notice {
            color: #6B7280;
            font-size: 14px;
            margin-top: 20px;
        }
        .footer {
            text-align: center;
            color: #9CA3AF;
            font-size: 12px;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #E5E7EB;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="logo">
            ${logo_section}
        </div>

        <h1>You're Invited!</h1>

        <p>Hello,</p>

        <p><strong>${inviter_name}</strong> has invited you to join <strong>${organization_name}</strong> on Leepi.ai.</p>

        <div class="invite-details">
            <p><strong>Organization:</strong> ${organization_name}</p>
            <p><strong>Your Role:</strong> ${role}</p>
            <p><strong>Invited by:</strong> ${inviter_name}</p>
        </div>

        ${custom_message_section}

        <div style="text-align: center;">
            <a href="${invitation_link}" class="cta-button">Accept Invitation</a>
        </div>

        <p class="expiry-notice">
            This invitation will expire on <strong>${expires_at}</strong>.
        </p>

        <p style="color: #6B7280; font-size: 14px;">
            If you didn't expect this invitation, you can safely ignore this email.
        </p>

        <div class="footer">
            <p>Leepi.ai - Intelligent Document Management</p>
            <p>If you're having trouble clicking the button, copy and paste this link into your browser:</p>
            <p style="word-break: break-all;">${invitation_link}</p>
        </div>
    </div>
</body>
</html>
""")


class InvitationTemplates:
    """
    Manager for invitation email templates.

    Provides methods for rendering invitation emails in both
    HTML and plain text formats.
    """

    def __init__(self, default_logo_url: Optional[str] = None):
        """
        Initialize the template manager.

        Args:
            default_logo_url: Default logo URL to use if none provided
        """
        self.default_logo_url = default_logo_url

    def render_text(self, context: InvitationEmailContext) -> str:
        """
        Render plain text invitation email.

        Args:
            context: Email context data

        Returns:
            Plain text email content
        """
        # Build custom message section
        custom_message_section = ""
        if context.custom_message:
            custom_message_section = f"\nMessage from {context.inviter_name}:\n\"{context.custom_message}\"\n"

        return INVITATION_TEXT_TEMPLATE.substitute(
            organization_name=context.organization_name,
            inviter_name=context.inviter_name,
            role=self._format_role(context.role),
            invitation_link=context.invitation_link,
            expires_at=context.expires_at,
            custom_message_section=custom_message_section,
        ).strip()

    def render_html(self, context: InvitationEmailContext) -> str:
        """
        Render HTML invitation email.

        Args:
            context: Email context data

        Returns:
            HTML email content
        """
        # Build logo section
        logo_url = context.logo_url or self.default_logo_url
        if logo_url:
            logo_section = f'<img src="{logo_url}" alt="{context.organization_name}">'
        else:
            logo_section = f'<h2 style="color: #3B82F6; margin: 0;">{context.organization_name}</h2>'

        # Build custom message section
        custom_message_section = ""
        if context.custom_message:
            custom_message_section = f'''
            <div class="custom-message">
                <p style="margin: 0;">"{context.custom_message}"</p>
                <p style="margin: 10px 0 0 0; font-size: 14px;">— {context.inviter_name}</p>
            </div>
            '''

        return INVITATION_HTML_TEMPLATE.substitute(
            organization_name=self._escape_html(context.organization_name),
            inviter_name=self._escape_html(context.inviter_name),
            role=self._format_role(context.role),
            invitation_link=context.invitation_link,
            expires_at=context.expires_at,
            logo_section=logo_section,
            custom_message_section=custom_message_section,
        )

    def render_both(
        self, context: InvitationEmailContext
    ) -> Dict[str, str]:
        """
        Render both HTML and plain text versions.

        Args:
            context: Email context data

        Returns:
            Dictionary with 'html' and 'text' keys
        """
        return {
            "html": self.render_html(context),
            "text": self.render_text(context),
        }

    def get_subject(self, context: InvitationEmailContext) -> str:
        """
        Get email subject line.

        Args:
            context: Email context data

        Returns:
            Email subject
        """
        return f"You're invited to join {context.organization_name} on Leepi.ai"

    def _format_role(self, role: str) -> str:
        """Format role name for display."""
        role_names = {
            "owner": "Owner",
            "admin": "Admin",
            "member": "Member",
            "viewer": "Viewer",
        }
        return role_names.get(role.lower(), role.title())

    def _escape_html(self, text: str) -> str:
        """Escape HTML special characters."""
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#x27;")
        )


# Reminder email template (for resending invitations)
REMINDER_TEXT_TEMPLATE = Template("""
Hello,

This is a reminder that you have a pending invitation to join ${organization_name} on Leepi.ai.

${inviter_name} invited you to join as a ${role}.

Click the link below to accept your invitation:
${invitation_link}

This invitation will expire on ${expires_at}.

If you're not interested, you can safely ignore this email.

Best regards,
The Leepi.ai Team
""")


class ReminderTemplates:
    """Templates for invitation reminder emails."""

    def render_text(self, context: InvitationEmailContext) -> str:
        """Render plain text reminder email."""
        return REMINDER_TEXT_TEMPLATE.substitute(
            organization_name=context.organization_name,
            inviter_name=context.inviter_name,
            role=context.role.title(),
            invitation_link=context.invitation_link,
            expires_at=context.expires_at,
        ).strip()

    def get_subject(self, context: InvitationEmailContext) -> str:
        """Get reminder email subject."""
        return f"Reminder: You're invited to join {context.organization_name}"
