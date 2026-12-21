#!/usr/bin/env python3
"""
Seed script for development data.

Creates the dev-user and dev-org records required for local development
when using the hardcoded X-User-Id and X-Org-Id headers.
"""

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Database path
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "leepi.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"


def seed_dev_data():
    """Insert dev user and organization if they don't exist."""
    engine = create_engine(DATABASE_URL)
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        # Check if dev-user exists
        result = session.execute(
            text("SELECT id FROM users WHERE id = :id"),
            {"id": "dev-user"}
        )
        user_exists = result.fetchone() is not None

        if not user_exists:
            print("Creating dev-user...")
            session.execute(
                text("""
                    INSERT INTO users (
                        id, email, is_active, is_verified, is_superuser, is_deleted,
                        auth_provider, preferences_json, current_org_id
                    ) VALUES (
                        :id, :email, :is_active, :is_verified, :is_superuser, :is_deleted,
                        :auth_provider, :preferences_json, :current_org_id
                    )
                """),
                {
                    "id": "dev-user",
                    "email": "dev@leepi.ai",
                    "is_active": True,
                    "is_verified": True,
                    "is_superuser": False,
                    "is_deleted": False,
                    "auth_provider": "email",
                    "preferences_json": "{}",
                    "current_org_id": "dev-org",
                }
            )
            print("  ✓ dev-user created")
        else:
            print("  ✓ dev-user already exists")

        # Check if dev-org exists
        result = session.execute(
            text("SELECT id FROM organizations WHERE id = :id"),
            {"id": "dev-org"}
        )
        org_exists = result.fetchone() is not None

        if not org_exists:
            print("Creating dev-org...")
            session.execute(
                text("""
                    INSERT INTO organizations (
                        id, name, slug, subscription_tier, is_personal,
                        is_deleted, owner_id, settings
                    ) VALUES (
                        :id, :name, :slug, :subscription_tier, :is_personal,
                        :is_deleted, :owner_id, :settings
                    )
                """),
                {
                    "id": "dev-org",
                    "name": "Development Organization",
                    "slug": "dev-org",
                    "subscription_tier": "pro",
                    "is_personal": False,
                    "is_deleted": False,
                    "owner_id": "dev-user",
                    "settings": "{}",
                }
            )
            print("  ✓ dev-org created")
        else:
            print("  ✓ dev-org already exists")

        session.commit()
        print("\n✅ Dev data seeded successfully!")

    except Exception as e:
        session.rollback()
        print(f"\n❌ Error seeding data: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    print("Seeding development data...")
    print(f"Database: {DB_PATH}\n")
    seed_dev_data()
