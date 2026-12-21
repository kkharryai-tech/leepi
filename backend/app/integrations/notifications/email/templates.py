"""
Email templates for notifications.

Provides HTML and plain text templates for various notification types.
All templates support dark mode via prefers-color-scheme.
"""

from typing import Optional, Tuple


def _get_base_styles() -> str:
    """Get base CSS styles for email templates."""
    return """
    <style>
        @media (prefers-color-scheme: dark) {
            .email-body {
                background-color: #1a1a2e !important;
                color: #e0e0e0 !important;
            }
            .email-container {
                background-color: #16213e !important;
            }
            .email-header {
                background-color: #0f3460 !important;
            }
            .email-content {
                background-color: #1a1a2e !important;
                color: #e0e0e0 !important;
            }
            .email-button {
                background-color: #4f46e5 !important;
            }
            .email-footer {
                color: #888 !important;
            }
            a {
                color: #818cf8 !important;
            }
        }
    </style>
    """


def _get_base_template(content: str, preview_text: str = "") -> str:
    """Wrap content in base email template."""
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="color-scheme" content="light dark">
    <meta name="supported-color-schemes" content="light dark">
    <title>Leepi.ai</title>
    {_get_base_styles()}
</head>
<body class="email-body" style="margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; background-color: #f5f5f5; color: #333;">
    <!-- Preview text -->
    <div style="display: none; max-height: 0; overflow: hidden;">
        {preview_text}
    </div>

    <!-- Email container -->
    <table role="presentation" class="email-container" cellpadding="0" cellspacing="0" width="100%" style="max-width: 600px; margin: 20px auto; background-color: #ffffff; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
        <!-- Header -->
        <tr>
            <td class="email-header" style="background-color: #4f46e5; padding: 24px; text-align: center; border-radius: 8px 8px 0 0;">
                <h1 style="color: #ffffff; margin: 0; font-size: 24px; font-weight: 600;">Leepi.ai</h1>
            </td>
        </tr>

        <!-- Content -->
        <tr>
            <td class="email-content" style="padding: 32px 24px;">
                {content}
            </td>
        </tr>

        <!-- Footer -->
        <tr>
            <td class="email-footer" style="padding: 24px; text-align: center; font-size: 12px; color: #666; border-top: 1px solid #eee;">
                <p style="margin: 0 0 8px 0;">
                    You're receiving this email because you're a member of Leepi.ai.
                </p>
                <p style="margin: 0;">
                    <a href="{{{{ unsubscribe_url }}}}" style="color: #4f46e5; text-decoration: underline;">Unsubscribe</a>
                </p>
                <p style="margin: 8px 0 0 0; color: #999;">
                    &copy; 2024 Leepi.ai. All rights reserved.
                </p>
            </td>
        </tr>
    </table>
</body>
</html>
"""


def _get_button(text: str, url: str) -> str:
    """Generate a styled button."""
    return f"""
    <table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="margin: 24px 0;">
        <tr>
            <td align="center">
                <a href="{url}" class="email-button" style="display: inline-block; padding: 14px 32px; background-color: #4f46e5; color: #ffffff !important; text-decoration: none; border-radius: 6px; font-weight: 600; font-size: 16px;">
                    {text}
                </a>
            </td>
        </tr>
    </table>
    """


def render_invitation_email(
    org_name: str,
    inviter_name: Optional[str],
    role: str,
    accept_url: str,
    expires_at: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Render invitation email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    inviter_text = f" {inviter_name} has" if inviter_name else "You've been"
    expires_text = f"<p style='margin: 16px 0; color: #666; font-size: 14px;'>This invitation expires on {expires_at}.</p>" if expires_at else ""

    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">You're Invited!</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            {inviter_text} invited you to join <strong>{org_name}</strong> as a <strong>{role}</strong>.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            Click the button below to accept this invitation and join the organization.
        </p>

        {_get_button("Accept Invitation", accept_url)}

        {expires_text}

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            If you weren't expecting this invitation, you can safely ignore this email.
        </p>

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #888;">
            Or copy and paste this link into your browser:<br>
            <a href="{accept_url}" style="color: #4f46e5; word-break: break-all;">{accept_url}</a>
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"You're invited to join {org_name}"
    )

    text_body = f"""
You're Invited to Join {org_name}!

{inviter_text} invited you to join {org_name} as a {role}.

Accept this invitation by visiting:
{accept_url}

{"This invitation expires on " + expires_at + "." if expires_at else ""}

If you weren't expecting this invitation, you can safely ignore this email.

---
Leepi.ai
"""

    return html_body, text_body


def render_member_removed_email(org_name: str) -> Tuple[str, str]:
    """
    Render member removed email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">Access Removed</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            Your access to <strong>{org_name}</strong> has been removed.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            You will no longer be able to access documents or resources associated with this organization.
        </p>

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            If you believe this was done in error, please contact the organization administrator.
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"Your access to {org_name} has been removed"
    )

    text_body = f"""
Access Removed

Your access to {org_name} has been removed.

You will no longer be able to access documents or resources associated with this organization.

If you believe this was done in error, please contact the organization administrator.

---
Leepi.ai
"""

    return html_body, text_body


def render_ownership_transfer_email(
    org_name: str,
    is_new_owner: bool,
    other_party_name: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Render ownership transfer email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    if is_new_owner:
        title = "You're Now the Owner"
        other_text = f" from {other_party_name}" if other_party_name else ""
        message = f"Ownership of <strong>{org_name}</strong> has been transferred to you{other_text}."
        additional = """
            <p style="margin: 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
                As the owner, you now have full control over the organization, including:
            </p>
            <ul style="margin: 0 0 16px 0; padding-left: 24px; color: #444;">
                <li>Managing organization settings</li>
                <li>Adding and removing members</li>
                <li>Managing billing and subscriptions</li>
                <li>Transferring ownership to someone else</li>
            </ul>
        """
    else:
        title = "Ownership Transferred"
        other_text = f" to {other_party_name}" if other_party_name else ""
        message = f"You have transferred ownership of <strong>{org_name}</strong>{other_text}."
        additional = """
            <p style="margin: 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
                You have been assigned the Admin role and will continue to have access to manage the organization.
            </p>
        """

    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">{title}</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            {message}
        </p>

        {additional}
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"Ownership of {org_name} has been transferred"
    )

    if is_new_owner:
        text_body = f"""
You're Now the Owner

Ownership of {org_name} has been transferred to you{f" from {other_party_name}" if other_party_name else ""}.

As the owner, you now have full control over the organization, including:
- Managing organization settings
- Adding and removing members
- Managing billing and subscriptions
- Transferring ownership to someone else

---
Leepi.ai
"""
    else:
        text_body = f"""
Ownership Transferred

You have transferred ownership of {org_name}{f" to {other_party_name}" if other_party_name else ""}.

You have been assigned the Admin role and will continue to have access to manage the organization.

---
Leepi.ai
"""

    return html_body, text_body


def render_welcome_email(
    user_name: Optional[str],
    org_name: str,
) -> Tuple[str, str]:
    """
    Render welcome email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    greeting = f"Hi {user_name}," if user_name else "Hi there,"

    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">Welcome to {org_name}!</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            {greeting}
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            You're now a member of <strong>{org_name}</strong> on Leepi.ai. Here's what you can do:
        </p>

        <ul style="margin: 0 0 16px 0; padding-left: 24px; color: #444;">
            <li><strong>Upload Documents</strong> - Add PDFs, Word docs, and more to your knowledge base</li>
            <li><strong>Ask Questions</strong> - Get instant answers from your documents</li>
            <li><strong>Collaborate</strong> - Work with your team on shared documents</li>
        </ul>

        {_get_button("Get Started", "https://leepi.ai/dashboard")}

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            Need help? Check out our <a href="https://leepi.ai/docs" style="color: #4f46e5;">documentation</a> or reach out to support.
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"Welcome to {org_name} on Leepi.ai!"
    )

    text_body = f"""
Welcome to {org_name}!

{greeting}

You're now a member of {org_name} on Leepi.ai. Here's what you can do:

- Upload Documents - Add PDFs, Word docs, and more to your knowledge base
- Ask Questions - Get instant answers from your documents
- Collaborate - Work with your team on shared documents

Get started at: https://leepi.ai/dashboard

Need help? Check out our documentation at https://leepi.ai/docs

---
Leepi.ai
"""

    return html_body, text_body


def render_role_changed_email(
    org_name: str,
    old_role: str,
    new_role: str,
) -> Tuple[str, str]:
    """
    Render role changed email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">Your Role Has Been Updated</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            Your role in <strong>{org_name}</strong> has been changed from <strong>{old_role}</strong> to <strong>{new_role}</strong>.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            This change may affect your permissions within the organization.
        </p>

        {_get_button("View Organization", "https://leepi.ai/dashboard")}

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            If you have questions about this change, please contact your organization administrator.
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"Your role in {org_name} has been updated to {new_role}"
    )

    text_body = f"""
Your Role Has Been Updated

Your role in {org_name} has been changed from {old_role} to {new_role}.

This change may affect your permissions within the organization.

If you have questions about this change, please contact your organization administrator.

---
Leepi.ai
"""

    return html_body, text_body


def render_folder_shared_email(
    folder_name: str,
    shared_by_name: Optional[str],
    permission: str,
    folder_url: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Render folder shared email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    sharer_text = f"{shared_by_name} has" if shared_by_name else "Someone has"
    permission_desc = "view" if permission == "viewer" else "view and edit"
    button_html = _get_button("Open Folder", folder_url) if folder_url else ""

    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">Folder Shared With You</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            {sharer_text} shared the folder <strong>{folder_name}</strong> with you.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            You have <strong>{permission}</strong> access, which allows you to {permission_desc} documents in this folder.
        </p>

        {button_html}

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            You can access this folder from your "Shared with me" section in Leepi.ai.
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"{sharer_text} shared {folder_name} with you"
    )

    text_body = f"""
Folder Shared With You

{sharer_text} shared the folder "{folder_name}" with you.

You have {permission} access, which allows you to {permission_desc} documents in this folder.

{f"Open the folder: {folder_url}" if folder_url else ""}

You can access this folder from your "Shared with me" section in Leepi.ai.

---
Leepi.ai
"""

    return html_body, text_body


def render_folder_access_changed_email(
    folder_name: str,
    old_permission: str,
    new_permission: str,
    changed_by_name: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Render folder access changed email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    changer_text = f"{changed_by_name} has" if changed_by_name else "Your access has been"
    new_permission_desc = "view" if new_permission == "viewer" else "view and edit"

    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">Folder Access Updated</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            {changer_text} updated your access to the folder <strong>{folder_name}</strong>.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            Your permission has been changed from <strong>{old_permission}</strong> to <strong>{new_permission}</strong>.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            With <strong>{new_permission}</strong> access, you can now {new_permission_desc} documents in this folder.
        </p>

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            If you have questions about this change, please contact the folder owner.
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"Your access to {folder_name} has been updated to {new_permission}"
    )

    text_body = f"""
Folder Access Updated

{changer_text} updated your access to the folder "{folder_name}".

Your permission has been changed from {old_permission} to {new_permission}.

With {new_permission} access, you can now {new_permission_desc} documents in this folder.

If you have questions about this change, please contact the folder owner.

---
Leepi.ai
"""

    return html_body, text_body


def render_folder_access_revoked_email(
    folder_name: str,
    revoked_by_name: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Render folder access revoked email template.

    Returns:
        Tuple of (html_body, text_body)
    """
    revoker_text = f"{revoked_by_name} has" if revoked_by_name else "Your access has been"

    html_content = f"""
        <h2 style="margin: 0 0 16px 0; font-size: 20px; color: #333;">Folder Access Revoked</h2>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            {revoker_text} revoked your access to the folder <strong>{folder_name}</strong>.
        </p>

        <p style="margin: 0 0 16px 0; font-size: 16px; line-height: 1.6; color: #444;">
            You will no longer be able to view or access documents in this folder.
        </p>

        <p style="margin: 16px 0 0 0; font-size: 14px; color: #666;">
            If you believe this was done in error, please contact the folder owner.
        </p>
    """

    html_body = _get_base_template(
        html_content,
        preview_text=f"Your access to {folder_name} has been revoked"
    )

    text_body = f"""
Folder Access Revoked

{revoker_text} revoked your access to the folder "{folder_name}".

You will no longer be able to view or access documents in this folder.

If you believe this was done in error, please contact the folder owner.

---
Leepi.ai
"""

    return html_body, text_body
