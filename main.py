"""FastAPI application for the SHL Assessment Recommender."""

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from agent import SHLAgent
from catalog import CatalogIndex
from models import ChatRequest, ChatResponse, HealthResponse

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global agent instance
agent: SHLAgent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the catalog and agent on startup."""
    global agent
    logger.info("Starting SHL Assessment Recommender...")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required")

    # Determine catalog path
    catalog_path = os.getenv("CATALOG_PATH", "shl_product_catalog.json")

    # If catalog doesn't exist locally, try to download it
    if not os.path.exists(catalog_path):
        logger.info("Catalog not found locally, downloading...")
        import httpx
        url = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                with open(catalog_path, "wb") as f:
                    f.write(resp.content)
                logger.info("Catalog downloaded successfully")
        except Exception as e:
            logger.error(f"Failed to download catalog: {e}")
            raise

    # Build the catalog index
    catalog = CatalogIndex(catalog_path)
    logger.info(f"Catalog loaded: {len(catalog.assessments)} assessments")

    # Initialize the agent
    agent = SHLAgent(catalog=catalog, api_key=api_key)
    logger.info("Agent initialized and ready to serve requests")

    yield

    logger.info("Shutting down SHL Assessment Recommender")


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for recommending SHL assessments",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint. Returns status ok when service is ready."""
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Process a conversation and return the agent's response.
    The API is stateless — the full conversation history is sent on every call.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    # Enforce turn limit: count total messages (should be max 8)
    if len(request.messages) > 8:
        logger.warning(f"Turn limit exceeded: {len(request.messages)} messages")

    response = agent.process_chat(request.messages)
    return response


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 10000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
