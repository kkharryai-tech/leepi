import asyncio
import os
import sys
from uuid import uuid4
import re

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, object_session
from sqlalchemy import select

# Mock models to avoid importing the whole app if possible, 
# but better to import real models to test exact behavior.
# Assuming we can import from app.
sys.path.append(os.getcwd())

from app.identity.auth.models import User
from app.identity.tenants.models import Organization, Membership, MembershipRole
from app.platform.database.connection import Base

# Use the provided public URL
DATABASE_URL = "postgresql+asyncpg://postgres:zUnqAdfTShXWKeqCYfTKbGxNgCcbYamr@mainline.proxy.rlwy.net:10924/railway"

async def debug_registration():
    print(f"🔌 Connecting to {DATABASE_URL.split('@')[-1]}...")
    engine = create_async_engine(DATABASE_URL, echo=True)
    AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with AsyncSessionLocal() as session:
        try:
            print("👤 Creating user...")
            email = f"debug_{int(uuid4().int)}@example.com"
            user = User(
                email=email,
                hashed_password="hashed_secret",
                full_name="Debug User",
                auth_provider="email",
                is_active=True,
                is_verified=False,
            )
            session.add(user)
            await session.flush()
            await session.refresh(user)
            print(f"✅ User created: {user.id}")

            print("🏢 Creating organization (mimicking AuthService)...")
            # Mimic the logic in AuthService.register
            slug_base = email.split('@')[0]
            slug = re.sub(r'[^a-z0-9-]', '-', slug_base.lower())[:40]
            slug = f"{slug}-{str(uuid4())[:8]}"
            
            personal_org = Organization(
                id=str(uuid4()),
                name=f"Debug Workspace",
                slug=slug,
                is_personal=True,
                owner_id=user.id,
                settings={},
            )

            # The fixed code block
            try:
                # Use the async session directly (mimicking self.user_repo.session)
                print("   Adding org to async session...")
                session.add(personal_org)
                print("   Attempting await session.flush()...")
                await session.flush()
                print("   ✅ Flush successful!")
                
                # Create owner membership
                membership = Membership(
                    id=str(uuid4()),
                    user_id=user.id,
                    org_id=personal_org.id,
                    role=MembershipRole.OWNER.value,
                )
                session.add(membership)
                await session.flush()
                
                # Set user's current org
                user.current_org_id = personal_org.id
                await session.flush()

            except Exception as e:
                print(f"   ❌ Caught unexpected exception: {type(e)}: {e}")

            # Now try to commit, which is what get_db does
            print("💾 Committing transaction...")
            await session.commit()
            print("✅ Commit successful!")

        except Exception as e:
            print(f"\n❌ CRITICAL ERROR during process: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            await session.close()
            await engine.dispose()

if __name__ == "__main__":
    asyncio.run(debug_registration())
