from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import AzureChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain.tools import Tool
from project.rag import Multimodel_RAG
import base64
import os
from typing import Optional
from dotenv import load_dotenv
load_dotenv()

# Initialize RAG engines
multimodel_rag = Multimodel_RAG()
text_engine, image_engine = multimodel_rag.get_retrieval_engine()

def image_to_base64(path: str) -> str:
    """Convert image to base64 string"""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        return f"Error loading image: {str(e)}"

def analyze_image(file_path: str, analysis_query: Optional[str] = None) -> str:
    """Analyze a specific image file with optional focused query"""
    try:
        # Verify file exists
        if not os.path.exists(file_path):
            return f"Error: Image file not found at {file_path}"
        
        # Convert image to base64
        image_b64 = image_to_base64(file_path)
        if image_b64.startswith("Error"):
            return image_b64
        
        # Create analysis prompt
        if analysis_query:
            prompt_text = f"Analyze this image focusing on: {analysis_query}. Provide detailed insights."
        else:
            prompt_text = """Analyze this image comprehensively. Describe:
1. What you see in the image
2. Key information, data, or insights
3. Any text, numbers, or labels visible
4. How this might be relevant to business or technical questions"""
        
        # Use vision model to analyze
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url", 
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                    }
                ]
            }
        ]
        
        # Initialize vision LLM for image analysis
        vision_llm = llm
        
        response = vision_llm.invoke(messages)
        
        result = f"Image Analysis for: {os.path.basename(file_path)}\n"
        result += f"Full path: {file_path}\n\n"
        result += response.content
        
        return result
        
    except Exception as e:
        return f"Error analyzing image: {str(e)}"

# ---- Tool 1: Text Retriever ----
def text_retriever(query: str) -> str:
    """Retrieve relevant text information from documents"""
    try:
        text_res = text_engine.query(query)
        result = ""
        if text_res.response:
            # Also include source information if available
            sources = []
            if hasattr(text_res, 'source_nodes'):
                for node in text_res.source_nodes[:3]:  # Top 3 sources
                    if hasattr(node, 'metadata') and 'filename' in node.metadata:
                        sources.append(node.metadata['filename'])
            
            result = f"Retrieved Information:\n{text_res.response}"
            if sources:
                result += f"\n\nSources: {', '.join(sources)}"

        query_result = multimodel_rag.retrieve_results_from_image_index(query)
        paths = []
        for node in query_result.nodes:
            if hasattr(node, 'metadata') and 'filepath' in node.metadata:
                paths.append(node.metadata['filepath'])

        if len(paths) > 0:
            image = paths[0]
            result += f"image result - {paths[0]}: {analyze_image(image)}"

        if len(result) > 0:
            return result
        else:
            return "No relavant information found"

    except Exception as e:
        return f"Error retrieving text: {str(e)}"


# ---- Define Tools ----
tools = [
    Tool(
        name="text_retriever",
        func=text_retriever,
        description="""Search and retrieve relevant text information from documents. 
        Input: A search query string.
        Use this when you need to find textual information, documentation, or written content."""
    ),
    Tool(
        name="analyze_image",
        func=analyze_image, 
        description="""Analyze a specific image file in detail.
        Input: file_path (required) and optional analysis_query for focused analysis.
        Format: 'file_path|analysis_query' or just 'file_path' for general analysis.
        """
    )
]

# ---- React Agent Prompt Template ----
react_prompt = PromptTemplate.from_template("""
You are an intelligent assistant with access to a multimodal knowledge base containing both text documents and images.

AVAILABLE TOOLS:
{tools}

TOOL USAGE FORMAT:
Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

GUIDELINES:
1. For questions about textual information: Use text_retriever first
2. For comprehensive answers: Combine both text and image analysis
3. When using analyze_image, you can provide focused queries like "analyze_image|/path/to/image.png|explain the sales trends shown"
4. Always provide context about your sources (documents, images analyzed)

CURRENT CONVERSATION:
{chat_history}

Question: {input}
{agent_scratchpad}
""")
# ---- Initialize LLM ----
llm = AzureChatOpenAI(
    model=os.environ.get('MODEL_NAME'),
    api_key=os.environ.get('AZURE_OPENAI_KEY'),
    azure_endpoint=os.environ.get('AZURE_OPENAI_BASE'), 
    api_version=os.environ.get('AZURE_OPENAI_VERSION'),
    temperature=0.1,
    max_tokens=2000
)

# ---- Create React Agent ----
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt
)

# ---- Memory ----
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# ---- Agent Executor ----
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True,
    max_iterations=5,
    early_stopping_method="generate",
    handle_parsing_errors=True
)

# ---- Usage Functions ----
def chat_with_agent(query: str) -> str:
    """Chat with the multimodal RAG agent"""
    try:
        response = agent_executor.invoke({"input": query})
        return response["output"]
    except Exception as e:
        return f"Error: {str(e)}"

def reset_conversation():
    """Reset the conversation memory"""
    memory.clear()

# ---- Example Usage ----
if __name__ == "__main__":
    # Test the agent
    print("=== Multimodal RAG Agent Ready ===")
    
    # Example queries
    query = "What information do you have about PROBLEM STATEMENT in knowledge base",
    
    print(f"\n--- Query: {query} ---")
    response = chat_with_agent(query)
    print(f"Response: {response}")