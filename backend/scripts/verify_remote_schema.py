import os
import sys
from sqlalchemy import create_engine, inspect, text
from dotenv import load_dotenv

load_dotenv()

def verify_remote_schema():
    """
    Connects to the remote PostgreSQL database and lists all tables and their row counts.
    """
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("⚠️  DATABASE_URL not found in environment.")
        database_url = input("Please paste your Railway PostgreSQL Connection URL: ").strip()
    
    if not database_url:
        print("❌ ERROR: No DATABASE_URL provided.")
        sys.exit(1)

    if "sqlite" in database_url:
        print(f"❌ ERROR: DATABASE_URL points to SQLite: {database_url}")
        print("Please provide the Remote PostgreSQL URL.")
        sys.exit(1)

    print(f"🔌 Connecting to database...")
    # Mask password for logging
    safe_url = database_url.split("@")[-1] if "@" in database_url else "..."
    print(f"   Target: ...@{safe_url}")

    try:
        engine = create_engine(database_url)
        inspector = inspect(engine)
        tables = inspector.get_table_names()

        if not tables:
            print("\n⚠️  WARNING: No tables found in the database.")
            return

        print(f"\n✅ Found {len(tables)} tables:")
        print("-" * 50)
        print(f"{'Table Name':<30} | {'Row Count':<10}")
        print("-" * 50)

        with engine.connect() as conn:
            for table in tables:
                try:
                    result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                    count = result.scalar()
                    print(f"{table:<30} | {count:<10}")
                    
                    # Inspect columns for key tables
                    if table in ["users", "organizations", "memberships"]:
                        print(f"   🔍 Columns for {table}:")
                        columns = inspector.get_columns(table)
                        col_names = [c['name'] for c in columns]
                        print(f"      Found: {', '.join(col_names)}")
                        
                        # Check for expected columns based on models
                        expected = []
                        if table == "organizations":
                            expected = ["slug", "subscription_tier", "is_personal", "settings"]
                        elif table == "users":
                            expected = ["current_org_id", "preferences_json"]
                            
                        missing = [c for c in expected if c not in col_names]
                        if missing:
                            print(f"      ❌ MISSING COLUMNS: {missing}")
                        else:
                            print(f"      ✅ All critical columns present")
                            
                except Exception as e:
                    print(f"{table:<30} | Error: {e}")

        print("-" * 50)
        print("\n✅ Verification Complete.")

    except Exception as e:
        print(f"\n❌ ERROR: Failed to connect or inspect database.")
        print(f"   Details: {e}")
        sys.exit(1)

if __name__ == "__main__":
    verify_remote_schema()
