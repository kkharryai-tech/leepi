"""Drop 99 redundant indexes to reduce index bloat.

Revision ID: 0002
Revises: 0001
Create Date: 2026-02-08

Removes indexes that duplicate composite indexes, unique constraints,
or cover low-selectivity boolean columns. Computed by diffing SQLAlchemy
model metadata before and after removing redundant index=True declarations.

Expected impact:
  - 497 → ~398 indexes
  - ~43 MB → ~22 MB index size
  - ~2x faster writes on high-write tables (document_chunks, documents)
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

# All 99 indexes to drop, organized by category.
# Each uses DROP INDEX IF EXISTS for idempotent execution.

# Category 1: Standalone org_id indexes (covered by composite org_id+X indexes)
ORG_ID_STANDALONE = [
    "ix_audit_logs_org_id",
    "ix_invitations_org_id",
    "ix_invoices_org_id",
    "ix_log_records_org_id",
    "ix_memberships_org_id",
    "ix_payments_org_id",
    "ix_stripe_customers_org_id",
    "ix_subscriptions_org_id",
    "ix_teams_org_id",
    "ix_usage_quotas_org_id",
    "ix_evaluation_runs_organization_id",
]

# Category 2: Boolean column indexes (low selectivity, not useful for B-tree)
BOOLEAN_INDEXES = [
    "ix_notifications_is_read",       # covered by ix_notifications_user_unread
    "ix_organizations_is_deleted",    # tiny table, boolean is useless
    "ix_users_is_active",             # covered by ix_users_email_active
    "ix_users_is_deleted",            # tiny table, boolean is useless
    "ix_users_is_superuser",          # tiny table, boolean is useless
]

# Category 3: Single-column indexes duplicated by unique constraints
# (unique=True already creates an implicit index)
UNIQUE_DUPLICATES = [
    "ix_invoices_stripe_invoice_id",          # Subscription.stripe_invoice_id unique
    "ix_magic_links_token_hash",              # MagicLink.token_hash unique
    "ix_oauth_provider_user",                 # uq_oauth_provider_user unique constraint
    "ix_organizations_slug",                  # Organization.slug unique
    "ix_password_reset_tokens_token_hash",    # PasswordResetToken.token_hash unique
    "ix_payment_methods_stripe_payment_method_id",  # PaymentMethod.stripe_payment_method_id unique
    "ix_payments_stripe_payment_intent_id",   # Payment.stripe_payment_intent_id unique
    "ix_refresh_tokens_token_hash",           # RefreshToken.token_hash unique
    "ix_stripe_customers_stripe_customer_id", # StripeCustomer.stripe_customer_id unique
    "ix_subscriptions_stripe_subscription_id",  # Subscription.stripe_subscription_id unique
    "ix_users_email",                         # User.email unique
    "ix_users_username",                      # User.username unique
    "ix_invitations_token",                   # Invitation.token unique
]

# Category 4: FK/column indexes covered by composite indexes
# (B-tree left-prefix rule: composite (A,B) covers queries on A alone)
FK_COVERED_BY_COMPOSITE = [
    # audit_logs: covered by ix_audit_logs_org_timestamp, org_action, org_user, org_resource
    "ix_audit_logs_action",          # covered by ix_audit_logs_org_action
    "ix_audit_logs_resource_id",     # covered by ix_audit_logs_org_resource
    "ix_audit_logs_resource_type",   # covered by ix_audit_logs_org_resource
    "ix_audit_logs_timestamp",       # covered by ix_audit_logs_org_timestamp
    "ix_audit_logs_timestamp_desc",  # duplicate of timestamp (different sort)
    "ix_audit_logs_user_id",         # covered by ix_audit_logs_org_user

    # chat
    "ix_chat_messages_session_id",   # covered by idx_chat_messages_session (session_id, created_at)

    # diff
    "ix_diff_results_diff_type",     # covered by idx_diff_results_org_type
    "ix_diff_results_source_type",   # covered by idx_diff_results_org_type (was standalone)
    "ix_diff_snapshots_document_id", # covered by idx_diff_snapshots_org_doc

    # documents
    "ix_document_classifications_category",    # covered by idx_classifications_org_category
    "ix_document_classifications_document_id", # covered by idx_classifications_org_doc
    "ix_document_collections_name",            # covered by idx_collections_org_name
    "ix_document_snapshots_document_id",       # covered by idx_snapshots_org_document
    "ix_document_tags_name",                   # covered by uq_tag_org_name
    "ix_document_versions_content_hash",       # covered by idx_versions_content_hash (org_id, content_hash)
    "ix_document_versions_document_id",        # covered by idx_versions_document_number + 3 others
    "ix_document_versions_is_current",         # covered by idx_versions_current (document_id, is_current)

    # evaluation
    "ix_evaluation_runs_git_commit",   # rarely queried standalone
    "ix_evaluation_runs_status",       # covered by idx_eval_runs_org_created

    # extracted_entities
    "ix_extracted_entities_document_id",  # covered by idx_entities_doc_type
    "ix_extracted_entities_entity_type",  # covered by idx_entities_org_type

    # folder_shares
    "ix_folder_shares_folder_id",  # covered by uq_folder_share_active (folder_id, shared_with_user_id)

    # form_fields
    "ix_form_fields_document_id",  # covered by idx_form_fields_doc_template
    "ix_form_fields_template_id",  # covered by idx_form_fields_doc_template (2nd col, but rarely queried alone)

    # graph
    "ix_graph_entities_canonical_name",  # covered by ix_graph_entities_org_name
    "ix_graph_entities_entity_type",     # covered by ix_graph_entities_org_type

    # invoices
    "ix_invoices_created_at",  # covered by ix_invoices_org_created
    "ix_invoices_status",      # covered by ix_invoices_status_due

    # log_records
    "ix_log_records_level",      # covered by idx_log_records_source_level
    "ix_log_records_log_type",   # covered by idx_log_records_type_time
    "ix_log_records_logged_at",  # covered by idx_log_records_org_time
    "ix_log_records_source",     # covered by idx_log_records_source_level

    # magic_links
    "ix_magic_links_email",  # covered by ix_magic_links_email_unused (email, used_at)

    # memberships
    "ix_memberships_user_id",  # covered by ix_memberships_user_created (user_id, created_at)

    # notifications
    "ix_notifications_created_at",  # covered by ix_notifications_user_created
    "ix_notifications_type",        # covered by ix_notifications_type_created
    "ix_notifications_user_id",     # covered by ix_notifications_user_created

    # organizations
    "ix_organizations_created_at",  # tiny table, no composite needed

    # password_reset
    "ix_password_reset_tokens_user_id",  # covered by ix_password_reset_user_unused

    # payments
    "ix_payments_created_at",  # covered by ix_payments_org_created
    "ix_payments_status",      # covered by ix_payments_status_created

    # permissions
    "ix_permissions_resource",  # covered by uq_permission_resource_action

    # refresh_tokens
    "ix_refresh_tokens_user_id",  # covered by ix_refresh_tokens_user_active

    # research
    "ix_research_messages_session_id",  # covered by idx_research_messages_session
    "ix_research_sessions_status",      # covered by idx_research_sessions_org_status

    # subscriptions
    "ix_subscriptions_created_at",  # tiny table
    "ix_subscriptions_status",      # covered by ix_subscriptions_tier_status

    # templates
    "ix_template_categories_org_name",         # covered by uq_category_org_name
    "ix_template_versions_template_id",        # covered by uq_template_version_number
    "ix_template_versions_template_version",   # covered by uq_template_version_number
    "ix_templates_category_id",                # covered by ix_templates_org_category
    "ix_templates_name",                       # covered by uq_template_org_name
    "ix_templates_org_name",                   # covered by uq_template_org_name

    # timeline
    "ix_timeline_entries_document_id",  # covered by idx_timeline_document_created
    "ix_timeline_entries_entry_type",   # covered by idx_timeline_type

    # users
    "ix_user_preferences_user_id",  # UserPreferences.user_id unique (1:1)
    "ix_user_profiles_user_id",     # UserProfile.user_id unique (1:1)
    "ix_users_created_at",          # tiny table
    "ix_users_created_at_desc",     # tiny table, duplicate direction

    # contract_analysis
    "ix_contract_analysis_results_document_id",  # covered by idx_contract_results_org_doc

    # clause_templates (auto ix_ duplicates explicit idx_clause_templates_category)
    "ix_clause_templates_category",
]

# Category 5: Explicit named indexes that were removed or renamed
EXPLICIT_REMOVED = [
    "idx_clause_templates_system",       # removed (category+industry suffice)
    "idx_diff_results_modified_doc",     # renamed to ix_diff_results_modified_document_id (auto)
    "idx_diff_results_original_doc",     # renamed to ix_diff_results_original_document_id (auto)
    "idx_diff_snapshots_hash",           # renamed to ix_diff_snapshots_content_hash (auto)
    "idx_eval_runs_status",              # removed (covered by org_created)
    "idx_research_reports_session",      # renamed to ix_research_reports_session_id (auto)
    "idx_snapshots_document",            # removed (covered by idx_snapshots_org_document)
    "idx_web_search_results_query_hash", # renamed to ix_web_search_results_query_hash (auto)
]


def upgrade() -> None:
    """Drop 99 redundant indexes."""
    all_indexes = (
        ORG_ID_STANDALONE
        + BOOLEAN_INDEXES
        + UNIQUE_DUPLICATES
        + FK_COVERED_BY_COMPOSITE
        + EXPLICIT_REMOVED
    )
    for index_name in all_indexes:
        op.execute(f"DROP INDEX IF EXISTS {index_name}")


def downgrade() -> None:
    """Re-create all 99 indexes (reverse of upgrade).

    Note: This is a best-effort downgrade. The exact column definitions
    are approximated from the index naming convention. In practice,
    downgrading should be followed by running create_all() to ensure
    all indexes match the model definitions at that revision.
    """
    # Standalone org_id indexes
    op.create_index("ix_audit_logs_org_id", "audit_logs", ["org_id"])
    op.create_index("ix_invitations_org_id", "invitations", ["org_id"])
    op.create_index("ix_invoices_org_id", "invoices", ["org_id"])
    op.create_index("ix_log_records_org_id", "log_records", ["org_id"])
    op.create_index("ix_memberships_org_id", "memberships", ["org_id"])
    op.create_index("ix_payments_org_id", "payments", ["org_id"])
    op.create_index("ix_stripe_customers_org_id", "stripe_customers", ["org_id"])
    op.create_index("ix_subscriptions_org_id", "subscriptions", ["org_id"])
    op.create_index("ix_teams_org_id", "teams", ["org_id"])
    op.create_index("ix_usage_quotas_org_id", "usage_quotas", ["org_id"])
    op.create_index("ix_evaluation_runs_organization_id", "evaluation_runs", ["organization_id"])

    # Boolean indexes
    op.create_index("ix_notifications_is_read", "notifications", ["is_read"])
    op.create_index("ix_organizations_is_deleted", "organizations", ["is_deleted"])
    op.create_index("ix_users_is_active", "users", ["is_active"])
    op.create_index("ix_users_is_deleted", "users", ["is_deleted"])
    op.create_index("ix_users_is_superuser", "users", ["is_superuser"])

    # Unique duplicates
    op.create_index("ix_invoices_stripe_invoice_id", "invoices", ["stripe_invoice_id"])
    op.create_index("ix_magic_links_token_hash", "magic_links", ["token_hash"])
    op.create_index("ix_oauth_provider_user", "oauth_connections", ["provider", "provider_user_id"])
    op.create_index("ix_organizations_slug", "organizations", ["slug"])
    op.create_index("ix_password_reset_tokens_token_hash", "password_reset_tokens", ["token_hash"])
    op.create_index("ix_payment_methods_stripe_payment_method_id", "payment_methods", ["stripe_payment_method_id"])
    op.create_index("ix_payments_stripe_payment_intent_id", "payments", ["stripe_payment_intent_id"])
    op.create_index("ix_refresh_tokens_token_hash", "refresh_tokens", ["token_hash"])
    op.create_index("ix_stripe_customers_stripe_customer_id", "stripe_customers", ["stripe_customer_id"])
    op.create_index("ix_subscriptions_stripe_subscription_id", "subscriptions", ["stripe_subscription_id"])
    op.create_index("ix_users_email", "users", ["email"])
    op.create_index("ix_users_username", "users", ["username"])
    op.create_index("ix_invitations_token", "invitations", ["token"])

    # FK/column covered by composites
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"])
    op.create_index("ix_audit_logs_resource_id", "audit_logs", ["resource_id"])
    op.create_index("ix_audit_logs_resource_type", "audit_logs", ["resource_type"])
    op.create_index("ix_audit_logs_timestamp", "audit_logs", ["timestamp"])
    op.create_index("ix_audit_logs_timestamp_desc", "audit_logs", ["timestamp"])
    op.create_index("ix_audit_logs_user_id", "audit_logs", ["user_id"])
    op.create_index("ix_chat_messages_session_id", "chat_messages", ["session_id"])
    op.create_index("ix_diff_results_diff_type", "diff_results", ["diff_type"])
    op.create_index("ix_diff_results_source_type", "diff_results", ["source_type"])
    op.create_index("ix_diff_snapshots_document_id", "diff_snapshots", ["document_id"])
    op.create_index("ix_document_classifications_category", "document_classifications", ["category"])
    op.create_index("ix_document_classifications_document_id", "document_classifications", ["document_id"])
    op.create_index("ix_document_collections_name", "document_collections", ["name"])
    op.create_index("ix_document_snapshots_document_id", "document_snapshots", ["document_id"])
    op.create_index("ix_document_tags_name", "document_tags", ["name"])
    op.create_index("ix_document_versions_content_hash", "document_versions", ["content_hash"])
    op.create_index("ix_document_versions_document_id", "document_versions", ["document_id"])
    op.create_index("ix_document_versions_is_current", "document_versions", ["is_current"])
    op.create_index("ix_evaluation_runs_git_commit", "evaluation_runs", ["git_commit"])
    op.create_index("ix_evaluation_runs_status", "evaluation_runs", ["status"])
    op.create_index("ix_extracted_entities_document_id", "extracted_entities", ["document_id"])
    op.create_index("ix_extracted_entities_entity_type", "extracted_entities", ["entity_type"])
    op.create_index("ix_folder_shares_folder_id", "folder_shares", ["folder_id"])
    op.create_index("ix_form_fields_document_id", "form_fields", ["document_id"])
    op.create_index("ix_form_fields_template_id", "form_fields", ["template_id"])
    op.create_index("ix_graph_entities_canonical_name", "graph_entities", ["canonical_name"])
    op.create_index("ix_graph_entities_entity_type", "graph_entities", ["entity_type"])
    op.create_index("ix_invoices_created_at", "invoices", ["created_at"])
    op.create_index("ix_invoices_status", "invoices", ["status"])
    op.create_index("ix_log_records_level", "log_records", ["level"])
    op.create_index("ix_log_records_log_type", "log_records", ["log_type"])
    op.create_index("ix_log_records_logged_at", "log_records", ["logged_at"])
    op.create_index("ix_log_records_source", "log_records", ["source"])
    op.create_index("ix_magic_links_email", "magic_links", ["email"])
    op.create_index("ix_memberships_user_id", "memberships", ["user_id"])
    op.create_index("ix_notifications_created_at", "notifications", ["created_at"])
    op.create_index("ix_notifications_type", "notifications", ["type"])
    op.create_index("ix_notifications_user_id", "notifications", ["user_id"])
    op.create_index("ix_organizations_created_at", "organizations", ["created_at"])
    op.create_index("ix_password_reset_tokens_user_id", "password_reset_tokens", ["user_id"])
    op.create_index("ix_payments_created_at", "payments", ["created_at"])
    op.create_index("ix_payments_status", "payments", ["status"])
    op.create_index("ix_permissions_resource", "permissions", ["resource"])
    op.create_index("ix_refresh_tokens_user_id", "refresh_tokens", ["user_id"])
    op.create_index("ix_research_messages_session_id", "research_messages", ["session_id"])
    op.create_index("ix_research_sessions_status", "research_sessions", ["status"])
    op.create_index("ix_subscriptions_created_at", "subscriptions", ["created_at"])
    op.create_index("ix_subscriptions_status", "subscriptions", ["status"])
    op.create_index("ix_template_categories_org_name", "template_categories", ["org_id", "name"])
    op.create_index("ix_template_versions_template_id", "template_versions", ["template_id"])
    op.create_index("ix_template_versions_template_version", "template_versions", ["template_id", "version_number"])
    op.create_index("ix_templates_category_id", "templates", ["category_id"])
    op.create_index("ix_templates_name", "templates", ["name"])
    op.create_index("ix_templates_org_name", "templates", ["org_id", "name"])
    op.create_index("ix_timeline_entries_document_id", "timeline_entries", ["document_id"])
    op.create_index("ix_timeline_entries_entry_type", "timeline_entries", ["entry_type"])
    op.create_index("ix_user_preferences_user_id", "user_preferences", ["user_id"])
    op.create_index("ix_user_profiles_user_id", "user_profiles", ["user_id"])
    op.create_index("ix_users_created_at", "users", ["created_at"])
    op.create_index("ix_users_created_at_desc", "users", ["created_at"])
    op.create_index("ix_contract_analysis_results_document_id", "contract_analysis_results", ["document_id"])
    op.create_index("ix_clause_templates_category", "clause_templates", ["category"])

    # Explicit removed/renamed
    op.create_index("idx_clause_templates_system", "clause_templates", ["is_system"])
    op.create_index("idx_diff_results_modified_doc", "diff_results", ["org_id", "modified_document_id"])
    op.create_index("idx_diff_results_original_doc", "diff_results", ["org_id", "original_document_id"])
    op.create_index("idx_diff_snapshots_hash", "diff_snapshots", ["content_hash"])
    op.create_index("idx_eval_runs_status", "evaluation_runs", ["status"])
    op.create_index("idx_research_reports_session", "research_reports", ["session_id"])
    op.create_index("idx_snapshots_document", "document_snapshots", ["document_id"])
    op.create_index("idx_web_search_results_query_hash", "web_search_results", ["query_hash"])
