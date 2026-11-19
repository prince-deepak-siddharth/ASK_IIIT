import uvicorn
import uuid
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

# Import the compiled graph from your agent.py file
from ask_iiit.agent import chatbot 

app = FastAPI(
    title="LangGraph RAG Chatbot Server",
    description="API server for your RAG agent with streaming and persistence."
)

class ChatRequest(BaseModel):
    query: str
    # thread_id is optional. If not provided, a new one will be created.
    thread_id: str | None = None

@app.get("/")
async def root():
    """A simple health check endpoint."""
    return {"status": "ok", "message": "LangGraph RAG server is running."}

@app.post("/chat/stream")
async def stream_chat(request: ChatRequest):
    """
    Main endpoint for streaming chat responses.
    Handles threading and token-by-token streaming.
    """
    
    # 1. Get or create a unique thread_id for persistence
    thread_id = request.thread_id or str(uuid.uuid4())
    print(f"--- Using Thread ID: {thread_id} ---")

    # 2. Set up the graph configuration
    config = {"configurable": {"thread_id": thread_id}}
    
    # 3. Create the input for the graph
    inputs = {"messages": [HumanMessage(content=request.query)]}

    # 4. Define the async generator for streaming
    async def event_stream():
        """
        This is the core streaming function.
        It uses `astream_events` to get token-by-token output from the LLM.
        """
        try:
            # `astream_events` streams all events (nodes, tools, LLMs)
            # We filter for just the LLM token events ("on_chat_model_stream")
            async for event in chatbot.astream_events(inputs, config, version="v2"):
                
                event_type = event["event"]
                
                # This is the event that contains the streamed tokens
                if event_type == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    # chunk is an AIMessageChunk
                    if chunk.content:
                        # Yield the token content
                        print(chunk.content, end="", flush=True) # Print to server console
                        yield chunk.content
                
                # You can uncomment this to see all graph events
                # else:
                #    print(f"--- Event: {event_type} | Data: {event['data']} ---")

            print("\n--- Stream complete ---")
            
        except Exception as e:
            print(f"--- STREAM ERROR: {e} ---")
            yield f"\n\nStream error: {e}"

    # 5. Return the streaming response
    return StreamingResponse(event_stream(), media_type="text/plain")

if __name__ == "__main__":
    # Run the server
    print("--- Starting FastAPI server... ---")
    uvicorn.run(app, host="0.0.0.0", port=8000)