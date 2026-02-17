🚀 The AI Leadership Insight Agent

This system is an Agentic RAG (Retrieval-Augmented Generation) assistant designed to transform raw corporate documents (like Adobe’s Annual Reports and Earnings Transcripts) into actionable executive intelligence.

Unlike standard AI chatbots that simply look up text, this agent follows a sophisticated reasoning loop to ensure every answer is safe, factual, and strategic.

🏗 System Architecture 

🛠 Tech Stack

    Orchestration: LangGraph (Stateful Agent Workflows)

    LLMs: Claude 4.5 Sonnet & Claude 3.5 Haiku (via AWS Bedrock)

    Database: ChromaDB (Vector) & BM25 (Lexical)

    Retrieval: Hybrid (Ensemble of Vector & BM25)

    Frameworks: LangChain, Boto3, LangGraph

    Environment: Python 3.13
🚀 Installation & Setup

    Clone the Repo:

    Environment Variables:
    Create a .env file with your AWS credentials:

    Copy all the input documents to the folder "company_docs"

    Run the Agent:
    ```bash
    python main.py
    ```
    
🔍 How It Works (The "Plain English" Flow)

1. Mission Guardrails: Every question is first checked by a "Gatekeeper" LLM. If you ask about a cake recipe or something off-topic, the agent politely refuses, ensuring it stays focused solely on corporate performance and strategy.

2. Smart Intent Routing: The agent analyzes your query. If you’re just saying "Hello," it responds directly. If you’re asking for data, it triggers a deep-dive research pipeline.

3. High-Precision Research: * Query Expansion: It rewrites your question into multiple variations to find the best possible information.
        - Hybrid Search: It searches the document database using both "Keyword matching" (for specific numbers) and "Semantic meaning" (for abstract concepts).

        - Reranking: It takes the top results and re-evaluates them to pick only the most relevant pieces of information.

4. Self-Correction Loop (Self-RAG): Before you ever see an answer, a "Verifier" node checks the output for two things:
        - Is it Hallucinated? It cross-references the answer against the source documents. If the AI made up a number, it's sent back to try again.

        - Is it Relevant? It ensures the answer actually addresses your specific question.

5. Strategic Synthesis (Task 2): For complex "should we" questions, the agent evolves. It performs an automated SWOT analysis (Strengths, Weaknesses, Opportunities, Threats) and provides a Strategic Recommendation with a confidence score, just like a human consultant would.


💡 Why This Matters

    Trust: The system is "hallucination-resistant" because it critiques its own work.

    Actionable: It doesn't just give you data; it gives you a "Decision-Support Briefing."

    Secure: Built-in guardrails prevent off-topic usage and ensure mission alignment.


Key Architectural Pillars

    Semantic Router: Uses Claude 3.5 Haiku to gatekeep queries, reducing latency and cost by bypassing RAG for simple interactions.

    Hybrid Retrieval (Vector + BM25): Combines semantic nuance with keyword precision, merged via Reciprocal Rank Fusion (RRF).

    Multi-Query Expansion: Automatically rewrites user queries into multiple variations to maximize document recall.

    Self-RAG (Verify Node): A dual-grader system that evaluates Faithfulness (grounding) and Answer Relevance to prevent hallucinations.



🧠 Lessons Learned & Key Insights

    Latency vs. Accuracy: Implementing the Haiku router will save in token costs and reduced "greeting" response times.

    State Persistence: Using LangGraph's MemorySaver allows the agent to remember context across multi-turn conversations without manual history management.

    The Hallucination Challenge: Standard RAG often misses nuances. The verify_node was essential for ensuring the LLM didn't "fill the gaps" with its own internal training data.