from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7,
)

tavily_tool = TavilySearch(
    max_results=3,
    topic="general",
    search_depth="basic",
    include_answer=False,
    include_raw_content=False,
)

agent = create_agent(
    model=llm,
    tools=[tavily_tool],
    system_prompt="""You are a helpful assistant with web search (Tavily).
Search only when the question needs current or external information.
Do at most ONE search unless the first result is clearly insufficient.
Answer concisely and include source URLs. Never make up information.""",
)

app = FastAPI(title="Search Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


@app.post("/ask")
def ask(request: QueryRequest):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": request.query}]}
    )
    return {"answer": response["messages"][-1].content}