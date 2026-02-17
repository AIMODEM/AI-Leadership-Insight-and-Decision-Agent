import os
# Import your provided class
from document_manager import DocumentManager 
from leadership_agent import LeadershipAgent

## Bulk testing with more examples was not done yet as I was getting ThrottlingException from Bedrock due to too many embedding requests in a short time. This is because the SemanticChunker sends every single sentence to the embedding model to compare their meanings. With too many documents, you are likely firing thousands of requests per minute, which quickly exhausts your Titan Embedding quota.
## Due to time constraints, I have not yet validated on validation dataset, but I have tested with a few example queries and it is working well.


def run_leadership_system():
    # 1. Initialize Ingestion (Only happens once or loads from disk)
    # Ensure you have a folder named 'company_docs' with your PDFs
    manager = DocumentManager(folder_path="./company_docs - Copy")
    retriever = manager.get_retriever()

    # 2. Initialize the Agent
    agent = LeadershipAgent(retriever)

    # 3. Execution Loop
    session_id = "leader_user_001"
    print("\n--- AI Leadership Insight Agent Online (Claude 4.5) ---")
    print("Type 'quit' to exit.")

    while True:
        user_query = input("\n[Leader]: ")
        if user_query.lower() in ["quit", "exit", "bye"]:
            break

        # thread_id enables the "chatbot with memory" requirement
        response = agent.ask(user_query, thread_id=session_id)
        print(f"\n[Agent]: {response}")

if __name__ == "__main__":
    run_leadership_system()