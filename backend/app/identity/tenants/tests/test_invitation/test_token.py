"""
Tests for invitation token module.
"""

from datetime import datetime, timedelta, timezone

from app.identity.tenants.invitation.token import (
    TOKEN_PREFIX,
    generate_invitation_token,
    generate_short_code,
    is_valid_token_format,
    extract_token_data,
    TokenMetadata,
    create_signed_token,
    verify_signed_token,
    generate_magic_link_token,
    hash_token,
    mask_token,
    calculate_token_expiry_seconds,
    is_token_expired,
)


class TestGenerateInvitationToken:
    """Tests for generate_invitation_token function."""

    def test_generates_token_with_prefix(self):
        """Test that token starts with prefix."""
        token = generate_invitation_token()
        assert token.startswith(TOKEN_PREFIX)

    def test_generates_unique_tokens(self):
        """Test that tokens are unique."""
        tokens = [generate_invitation_token() for _ in range(100)]
        assert len(set(tokens)) == 100

    def test_token_is_url_safe(self):
        """Test that token is URL safe."""
        token = generate_invitation_token()
        # URL safe characters
        assert all(c.isalnum() or c in "-_" for c in token[len(TOKEN_PREFIX):])


class TestGenerateShortCode:
    """Tests for generate_short_code function."""

    def test_generates_numeric_code(self):
        """Test that code is numeric."""
        code = generate_short_code()
        assert code.isdigit()

    def test_generates_correct_length(self):
        """Test that code has correct length."""
        code = generate_short_code(length=6)
        assert len(code) == 6

        code = generate_short_code(length=8)
        assert len(code) == 8

    def test_pads_with_zeros(self):
        """Test that short codes are padded with zeros."""
        # Generate many codes to likely get one that needs padding
        codes = [generate_short_code(length=6) for _ in range(1000)]
        # All should be 6 digits
        assert all(len(code) == 6 for code in codes)


class TestIsValidTokenFormat:
    """Tests for is_valid_token_format function."""

    def test_valid_token_format(self):
        """Test valid token format."""
        token = generate_invitation_token()
        assert is_valid_token_format(token) is True

    def test_invalid_without_prefix(self):
        """Test token without prefix is invalid."""
        assert is_valid_token_format("sometoken12345") is False

    def test_invalid_too_short(self):
        """Test short token is invalid."""
        assert is_valid_token_format(f"{TOKEN_PREFIX}abc") is False

    def test_invalid_empty(self):
        """Test empty string is invalid."""
        assert is_valid_token_format("") is False

    def test_invalid_none(self):
        """Test None is invalid."""
        assert is_valid_token_format(None) is False


class TestExtractTokenData:
    """Tests for extract_token_data function."""

    def test_extracts_data_from_valid_token(self):
        """Test extracting data from valid token."""
        token = generate_invitation_token()
        data = extract_token_data(token)

        assert data is not None
        assert not data.startswith(TOKEN_PREFIX)

    def test_returns_none_for_invalid_token(self):
        """Test returning None for invalid token."""
        assert extract_token_data("invalid") is None
        assert extract_token_data("") is None


class TestTokenMetadata:
    """Tests for TokenMetadata dataclass."""

    def test_creates_metadata(self):
        """Test creating metadata."""
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=7)

        metadata = TokenMetadata(
            org_id="org-123",
            email="test@example.com",
            role="member",
            expires_at=expires,
            created_at=now,
        )

        assert metadata.org_id == "org-123"
        assert metadata.email == "test@example.com"
        assert metadata.role == "member"


class TestSignedTokens:
    """Tests for signed token creation and verification."""

    def test_create_signed_token(self):
        """Test creating a signed token."""
        now = datetime.now(timezone.utc)
        metadata = TokenMetadata(
            org_id="org-123",
            email="test@example.com",
            role="member",
            expires_at=now + timedelta(days=7),
            created_at=now,
        )

        token = create_signed_token(metadata, "secret-key")

        assert token.startswith(TOKEN_PREFIX)

    def test_verify_signed_token_valid(self):
        """Test verifying a valid signed token."""
        now = datetime.now(timezone.utc)
        metadata = TokenMetadata(
            org_id="org-123",
            email="test@example.com",
            role="member",
            expires_at=now + timedelta(days=7),
            created_at=now,
        )

        token = create_signed_token(metadata, "secret-key")
        is_valid = verify_signed_token(token, metadata, "secret-key")

        assert is_valid is True

    def test_verify_signed_token_wrong_key(self):
        """Test verifying with wrong key fails."""
        now = datetime.now(timezone.utc)
        metadata = TokenMetadata(
            org_id="org-123",
            email="test@example.com",
            role="member",
            expires_at=now + timedelta(days=7),
            created_at=now,
        )

        token = create_signed_token(metadata, "secret-key")
        is_valid = verify_signed_token(token, metadata, "wrong-key")

        assert is_valid is False

    def test_verify_signed_token_wrong_metadata(self):
        """Test verifying with wrong metadata fails."""
        now = datetime.now(timezone.utc)
        metadata = TokenMetadata(
            org_id="org-123",
            email="test@example.com",
            role="member",
            expires_at=now + timedelta(days=7),
            created_at=now,
        )

        token = create_signed_token(metadata, "secret-key")

        wrong_metadata = TokenMetadata(
            org_id="org-456",  # Different org
            email="test@example.com",
            role="member",
            expires_at=now + timedelta(days=7),
            created_at=now,
        )
        is_valid = verify_signed_token(token, wrong_metadata, "secret-key")

        assert is_valid is False


class TestGenerateMagicLinkToken:
    """Tests for generate_magic_link_token function."""

    def test_generates_token(self):
        """Test that token is generated."""
        token = generate_magic_link_token()
        assert token is not None
        assert len(token) > 0

    def test_generates_unique_tokens(self):
        """Test that tokens are unique."""
        tokens = [generate_magic_link_token() for _ in range(100)]
        assert len(set(tokens)) == 100


class TestHashToken:
    """Tests for hash_token function."""

    def test_hashes_token(self):
        """Test that token is hashed."""
        token = "test-token"
        hashed = hash_token(token)

        assert hashed != token
        assert len(hashed) == 64  # SHA256 hex

    def test_consistent_hashing(self):
        """Test that same token produces same hash."""
        token = "test-token"
        hash1 = hash_token(token)
        hash2 = hash_token(token)

        assert hash1 == hash2


class TestMaskToken:
    """Tests for mask_token function."""

    def test_masks_token(self):
        """Test that token is masked."""
        token = "inv_abcdefghijklmnop"
        masked = mask_token(token, visible_chars=8)

        assert masked.startswith("inv_abcd")
        assert "****" in masked

    def test_short_token_not_masked(self):
        """Test that short token is not masked."""
        token = "short"
        masked = mask_token(token, visible_chars=10)

        assert masked == token


class TestCalculateTokenExpirySeconds:
    """Tests for calculate_token_expiry_seconds function."""

    def test_future_expiry(self):
        """Test calculating future expiry."""
        expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        seconds = calculate_token_expiry_seconds(expires_at)

        assert seconds > 0
        assert seconds <= 3600

    def test_past_expiry(self):
        """Test calculating past expiry."""
        expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        seconds = calculate_token_expiry_seconds(expires_at)

        assert seconds < 0


class TestIsTokenExpired:
    """Tests for is_token_expired function."""

    def test_future_not_expired(self):
        """Test that future expiry is not expired."""
        expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        assert is_token_expired(expires_at) is False

    def test_past_expired(self):
        """Test that past expiry is expired."""
        expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
        assert is_token_expired(expires_at) is True

    def test_now_expired(self):
        """Test that current time is expired."""
        expires_at = datetime.now(timezone.utc)
        assert is_token_expired(expires_at) is True
