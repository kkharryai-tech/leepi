import asyncio
import os
import sys

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from app.platform.database.connection import get_async_db_context
from app.observability.evaluation.service import EvaluationService

async def main():
    print("Starting RAGAS evaluation...")
    
    # Get database session
    async with get_async_db_context() as session:
        try:
            # Initialize service
            # Assuming a default org_id for testing
            org_id = "default-org" 
            service = EvaluationService(session, org_id)
            
            # Create evaluation run
            print("Creating evaluation run...")
            run = await service.create_evaluation_run(
                name="Verification Run",
                sample_size=5 # Small sample for quick verification
            )
            
            print(f"Run created: {run.id}. Waiting for completion...")
            
            # Poll for completion
            while True:
                details = await service.get_evaluation_run(run.id)
                if details.status in ["completed", "failed"]:
                    break
                print(f"Status: {details.status}...")
                await asyncio.sleep(5)
            
            if details.status == "completed":
                print("\nEvaluation Completed Successfully!")
                print(f"Faithfulness: {details.avg_faithfulness}")
                print(f"Answer Relevancy: {details.avg_answer_relevancy}")
                print(f"Context Precision: {details.avg_context_precision}")
                print(f"Context Recall: {details.avg_context_recall}")
            else:
                print(f"\nEvaluation Failed: {details.error_message}")
                
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            pass # Exit after one session usage

if __name__ == "__main__":
    asyncio.run(main())
