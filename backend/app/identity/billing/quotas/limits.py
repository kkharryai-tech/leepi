"""
Tier-based quota limits and pricing configuration.

Defines quotas, features, and pricing for each subscription tier.
"""

from typing import Dict, Any

from app.identity.tenants.models import SubscriptionTier


# === Quota Limits by Tier ===

TIER_QUOTAS: Dict[SubscriptionTier, Dict[str, Any]] = {
    SubscriptionTier.FREE: {
        "monthly_token_limit": 100_000,
        "max_documents": 10,
        "storage_limit_bytes": 100 * 1024 * 1024,  # 100 MB
        "daily_query_limit": 15,
        "max_members": 1,
        # Folder & Sharing limits
        "max_folders": 3,
        "max_folder_depth": 2,
        "max_collaborators_per_folder": 1,
        "max_total_shares": 3,
        # Upload limits
        "max_files_per_upload": 3,
        "max_upload_size_mb": 50,
        "max_pages_per_document": 150,
        "daily_upload_limit": 3,
        # Report limits
        "max_report_template_queries": 1,
        "max_report_llm_queries": 1,
        "max_report_custom_queries": 0,
        "report_web_search": False,
        # Processing Engine Limits
        "enable_llamaparse": False,
        "enable_advanced_ocr": False,
        "enable_premium_office": False,
        "llamaparse_max_pages_per_month": 0,
        "processing_quality": "basic",
        # Agent Workflow Limits
        "workflow_executions_per_month": 3,
        "max_concurrent_workflows": 1,
        "reference_packs_enabled": False,
        # Tools
        "daily_tools_limit": 3,
        # Multimodal Processing
        "enable_vision_captioning": False,
        "enable_audio_transcription": False,
        "enable_video_processing": False,
        "vision_max_images_per_document": 0,
        "max_audio_duration_minutes": 0,
        "video_max_duration_minutes": 0,
        "video_max_keyframes": 0,
        # Vision OCR (scanned PDF extraction via GPT-4o)
        "enable_vision_ocr": False,
        "vision_ocr_max_pages": 0,
        # Connector Limits
        "connector_accounts": 0,
        "connector_imports_monthly": 0,
        # Retention (-1 = unlimited)
        "retention_days": 90,
    },
    SubscriptionTier.STARTER: {
        "monthly_token_limit": 1_000_000,
        "max_documents": -1,
        "storage_limit_bytes": -1,
        "daily_query_limit": 500,
        "max_members": 5,
        # Folder & Sharing limits
        "max_folders": 25,
        "max_folder_depth": 5,
        "max_collaborators_per_folder": 5,
        "max_total_shares": 25,
        # Upload limits
        "max_files_per_upload": 10,
        "max_upload_size_mb": 50,
        "max_pages_per_document": 1_000,
        "daily_upload_limit": 25,
        # Report limits
        "max_report_template_queries": 3,
        "max_report_llm_queries": 5,
        "max_report_custom_queries": 3,
        "report_web_search": False,
        # Processing Engine Limits
        "enable_llamaparse": True,
        "enable_advanced_ocr": True,
        "enable_premium_office": False,
        "llamaparse_max_pages_per_month": 500,
        "processing_quality": "standard",
        # Agent Workflow Limits
        "workflow_executions_per_month": 50,
        "max_concurrent_workflows": 2,
        "reference_packs_enabled": False,
        # Tools
        "daily_tools_limit": 25,
        # Multimodal Processing
        "enable_vision_captioning": True,
        "enable_audio_transcription": True,
        "enable_video_processing": False,
        "vision_max_images_per_document": 10,
        "max_audio_duration_minutes": 30,
        "video_max_duration_minutes": 0,
        "video_max_keyframes": 0,
        # Vision OCR (scanned PDF extraction via GPT-4o)
        "enable_vision_ocr": True,
        "vision_ocr_max_pages": 10,
        # Connector Limits
        "connector_accounts": 1,
        "connector_imports_monthly": 50,
        # Retention (-1 = unlimited)
        "retention_days": -1,
    },
    SubscriptionTier.PRO: {
        "monthly_token_limit": 10_000_000,
        "max_documents": -1,
        "storage_limit_bytes": -1,
        "daily_query_limit": 5_000,
        "max_members": 25,
        # Folder & Sharing limits (-1 = unlimited)
        "max_folders": -1,
        "max_folder_depth": 10,
        "max_collaborators_per_folder": 25,
        "max_total_shares": 250,
        # Upload limits
        "max_files_per_upload": 10,
        "max_upload_size_mb": 50,
        "max_pages_per_document": 5_000,
        "daily_upload_limit": 100,
        # Report limits
        "max_report_template_queries": 5,
        "max_report_llm_queries": 10,
        "max_report_custom_queries": 5,
        "report_web_search": True,
        # Processing Engine Limits
        "enable_llamaparse": True,
        "enable_advanced_ocr": True,
        "enable_premium_office": True,
        "llamaparse_max_pages_per_month": 5_000,
        "processing_quality": "premium",
        # Agent Workflow Limits
        "workflow_executions_per_month": 500,
        "max_concurrent_workflows": 5,
        "reference_packs_enabled": True,
        # Tools
        "daily_tools_limit": 100,
        # Multimodal Processing
        "enable_vision_captioning": True,
        "enable_audio_transcription": True,
        "enable_video_processing": True,
        "vision_max_images_per_document": 50,
        "max_audio_duration_minutes": 120,
        "video_max_duration_minutes": 30,
        "video_max_keyframes": 10,
        # Vision OCR (scanned PDF extraction via GPT-4o)
        "enable_vision_ocr": True,
        "vision_ocr_max_pages": 50,
        # Connector Limits
        "connector_accounts": 3,
        "connector_imports_monthly": 500,
        # Retention (-1 = unlimited)
        "retention_days": -1,
    },
    SubscriptionTier.BUSINESS: {
        "monthly_token_limit": 100_000_000,
        "max_documents": -1,
        "storage_limit_bytes": -1,
        "daily_query_limit": 50_000,
        "max_members": 100,
        # Folder & Sharing limits (-1 = unlimited)
        "max_folders": -1,
        "max_folder_depth": 10,
        "max_collaborators_per_folder": -1,
        "max_total_shares": -1,
        # Upload limits
        "max_files_per_upload": 10,
        "max_upload_size_mb": 50,
        "max_pages_per_document": -1,
        "daily_upload_limit": -1,
        # Report limits
        "max_report_template_queries": 5,
        "max_report_llm_queries": 10,
        "max_report_custom_queries": 10,
        "report_web_search": True,
        # Processing Engine Limits
        "enable_llamaparse": True,
        "enable_advanced_ocr": True,
        "enable_premium_office": True,
        "llamaparse_max_pages_per_month": 50_000,
        "processing_quality": "premium",
        # Agent Workflow Limits (-1 = unlimited)
        "workflow_executions_per_month": -1,
        "max_concurrent_workflows": 10,
        "reference_packs_enabled": True,
        # Tools (-1 = unlimited)
        "daily_tools_limit": -1,
        # Multimodal Processing
        "enable_vision_captioning": True,
        "enable_audio_transcription": True,
        "enable_video_processing": True,
        "vision_max_images_per_document": 200,
        "max_audio_duration_minutes": 480,
        "video_max_duration_minutes": 120,
        "video_max_keyframes": 40,
        # Vision OCR (scanned PDF extraction via GPT-4o)
        "enable_vision_ocr": True,
        "vision_ocr_max_pages": 200,
        # Connector Limits (-1 = unlimited)
        "connector_accounts": -1,
        "connector_imports_monthly": -1,
        # Retention (-1 = unlimited)
        "retention_days": -1,
    },
}


# === Feature Flags by Tier ===

TIER_FEATURES: Dict[SubscriptionTier, Dict[str, bool]] = {
    SubscriptionTier.FREE: {
        "api_access": False,
        "connectors": False,
        "sharing": False,
    },
    SubscriptionTier.STARTER: {
        "api_access": True,
        "connectors": True,
        "sharing": True,
    },
    SubscriptionTier.PRO: {
        "api_access": True,
        "connectors": True,
        "sharing": True,
    },
    SubscriptionTier.BUSINESS: {
        "api_access": True,
        "connectors": True,
        "sharing": True,
    },
}


# === Pricing by Tier (in cents) ===

TIER_PRICING: Dict[SubscriptionTier, Dict[str, Any]] = {
    SubscriptionTier.FREE: {
        "name": "Free",
        "description": "For individuals getting started",
        "price_monthly_cents": 0,
        "price_yearly_cents": 0,
        "is_popular": False,
    },
    SubscriptionTier.STARTER: {
        "name": "Starter",
        "description": "For small teams and growing projects",
        "price_monthly_cents": 1500,  # $15/month
        "price_yearly_cents": 14400,  # $144/year (save 20%)
        "is_popular": False,
    },
    SubscriptionTier.PRO: {
        "name": "Pro",
        "description": "For professional teams with advanced needs",
        "price_monthly_cents": 4900,  # $49/month
        "price_yearly_cents": 47000,  # $470/year (save 20%)
        "is_popular": True,
    },
    SubscriptionTier.BUSINESS: {
        "name": "Business",
        "description": "For enterprises requiring full capabilities",
        "price_monthly_cents": 19900,  # $199/month
        "price_yearly_cents": 191000,  # $1910/year (save 20%)
        "is_popular": False,
    },
}


# === Helper Functions ===

def get_quota_limits(tier: SubscriptionTier) -> Dict[str, Any]:
    """
    Get quota limits for a subscription tier.

    Args:
        tier: The subscription tier

    Returns:
        Dictionary of quota limits
    """
    return TIER_QUOTAS.get(tier, TIER_QUOTAS[SubscriptionTier.FREE])


def get_tier_features(tier: SubscriptionTier) -> Dict[str, bool]:
    """
    Get feature flags for a subscription tier.

    Args:
        tier: The subscription tier

    Returns:
        Dictionary of feature flags
    """
    return TIER_FEATURES.get(tier, TIER_FEATURES[SubscriptionTier.FREE])


def get_tier_pricing(tier: SubscriptionTier) -> Dict[str, Any]:
    """
    Get pricing information for a subscription tier.

    Args:
        tier: The subscription tier

    Returns:
        Dictionary of pricing info
    """
    pricing = TIER_PRICING.get(tier, TIER_PRICING[SubscriptionTier.FREE])
    # Calculate derived values
    monthly = pricing["price_monthly_cents"]
    yearly = pricing["price_yearly_cents"]
    yearly_monthly_equivalent = yearly / 12 if yearly > 0 else 0

    return {
        **pricing,
        "price_monthly_dollars": monthly / 100,
        "price_yearly_dollars": yearly / 100,
        "yearly_monthly_equivalent_cents": int(yearly_monthly_equivalent),
        "yearly_monthly_equivalent_dollars": yearly_monthly_equivalent / 100,
        "yearly_savings_percent": (
            ((monthly * 12 - yearly) / (monthly * 12) * 100)
            if monthly > 0 else 0
        ),
    }


def get_all_pricing() -> Dict[str, Any]:
    """
    Get pricing information for all tiers.

    Returns:
        Dictionary with tier names as keys and pricing info as values
    """
    return {
        tier.value: get_tier_pricing(tier)
        for tier in SubscriptionTier
    }


def compare_tiers(current: SubscriptionTier, target: SubscriptionTier) -> str:
    """
    Compare two tiers and return the change type.

    Args:
        current: Current subscription tier
        target: Target subscription tier

    Returns:
        "upgrade", "downgrade", or "same"
    """
    tier_order = [
        SubscriptionTier.FREE,
        SubscriptionTier.STARTER,
        SubscriptionTier.PRO,
        SubscriptionTier.BUSINESS,
    ]

    current_idx = tier_order.index(current)
    target_idx = tier_order.index(target)

    if target_idx > current_idx:
        return "upgrade"
    elif target_idx < current_idx:
        return "downgrade"
    return "same"


def can_downgrade_safely(
    current_tier: SubscriptionTier,
    target_tier: SubscriptionTier,
    current_usage: Dict[str, int],
) -> tuple[bool, list[str]]:
    """
    Check if a tier downgrade is safe given current usage.

    Args:
        current_tier: Current subscription tier
        target_tier: Target subscription tier
        current_usage: Dictionary of current usage values

    Returns:
        Tuple of (is_safe, list of reasons if not safe)
    """
    target_quotas = get_quota_limits(target_tier)
    issues = []

    # Check each quota type (skip if unlimited = -1)
    max_docs = target_quotas["max_documents"]
    if max_docs > 0 and current_usage.get("documents", 0) > max_docs:
        issues.append(
            f"Documents ({current_usage['documents']}) exceeds new limit ({max_docs})"
        )

    storage_limit = target_quotas["storage_limit_bytes"]
    if storage_limit > 0 and current_usage.get("storage_bytes", 0) > storage_limit:
        current_gb = current_usage["storage_bytes"] / (1024 * 1024 * 1024)
        limit_gb = storage_limit / (1024 * 1024 * 1024)
        issues.append(
            f"Storage ({current_gb:.2f} GB) exceeds new limit ({limit_gb:.2f} GB)"
        )

    if current_usage.get("members", 0) > target_quotas["max_members"]:
        issues.append(
            f"Members ({current_usage['members']}) exceeds new limit ({target_quotas['max_members']})"
        )

    # Check folder/sharing quotas (skip if unlimited = -1)
    max_folders = target_quotas.get("max_folders", -1)
    if max_folders > 0 and current_usage.get("folders", 0) > max_folders:
        issues.append(
            f"Folders ({current_usage['folders']}) exceeds new limit ({max_folders})"
        )

    max_total_shares = target_quotas.get("max_total_shares", -1)
    if max_total_shares > 0 and current_usage.get("total_shares", 0) > max_total_shares:
        issues.append(
            f"Total shares ({current_usage['total_shares']}) exceeds new limit ({max_total_shares})"
        )

    return len(issues) == 0, issues


# === Constants ===

# Trial period in days
DEFAULT_TRIAL_DAYS = 14

# Grace period after payment failure (days)
PAYMENT_GRACE_PERIOD_DAYS = 3

# Warning thresholds (percentage)
QUOTA_WARNING_THRESHOLD = 80
QUOTA_CRITICAL_THRESHOLD = 95

# Stripe price IDs (populated from environment in production)
STRIPE_PRICE_IDS: Dict[str, Dict[str, str]] = {
    "development": {
        f"{SubscriptionTier.STARTER.value}_monthly": "price_starter_monthly_test",
        f"{SubscriptionTier.STARTER.value}_yearly": "price_starter_yearly_test",
        f"{SubscriptionTier.PRO.value}_monthly": "price_pro_monthly_test",
        f"{SubscriptionTier.PRO.value}_yearly": "price_pro_yearly_test",
        f"{SubscriptionTier.BUSINESS.value}_monthly": "price_business_monthly_test",
        f"{SubscriptionTier.BUSINESS.value}_yearly": "price_business_yearly_test",
    },
    "production": {
        # These would be set from environment variables
    },
}


def get_stripe_price_id(tier: SubscriptionTier, interval: str, environment: str = "development") -> str:
    """
    Get Stripe price ID for a tier and billing interval.

    Args:
        tier: Subscription tier
        interval: "monthly" or "yearly"
        environment: "development" or "production"

    Returns:
        Stripe price ID string
    """
    if tier == SubscriptionTier.FREE:
        return ""  # Free tier doesn't have a Stripe price

    env_prices = STRIPE_PRICE_IDS.get(environment, STRIPE_PRICE_IDS["development"])
    key = f"{tier.value}_{interval}"
    return env_prices.get(key, "")
