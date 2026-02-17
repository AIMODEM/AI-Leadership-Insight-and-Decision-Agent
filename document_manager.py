import os
import boto3
from dotenv import load_dotenv

# Updated imports for LangChain v0.2+ 
from langchain_community.document_loaders import PyPDFDirectoryLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_aws import BedrockEmbeddings
from langchain_chroma import Chroma

## Hybrid Search: BM25Retriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# Load credentials from .env
load_dotenv()

import boto3
from botocore.config import Config
from langchain_aws import ChatBedrock

class DocumentManager:
    """
    Handles ingestion and vector storage with explicit AWS credentials and modern imports.
    """
    def __init__(self, folder_path: str, db_dir: str = "./leadership_db"):
        self.folder_path = folder_path
        self.db_dir = db_dir
        # self.docs = ""
        
        # Explicit Bedrock Runtime client
        print("--- [INFO] Initialized Bedrock Runtime Client ---")
        # 1. Create a custom botocore config
        custom_config = Config(
            read_timeout=300,       # Increase from default 60 to 300 seconds
            connect_timeout=60,    # Connection attempt timeout
            retries={"max_attempts": 3} # Optional: retry on transient errors
        )
        bedrock_runtime = boto3.client(
            service_name="bedrock-runtime",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            config=custom_config,
        )

        print("--- [INFO] Initialized BedrockEmbeddings ---")
        self.embeddings = BedrockEmbeddings(
            model_id="amazon.titan-embed-text-v1",
            client=bedrock_runtime
        )
        
        self.vector_store = self._initialize_db()

    def _initialize_db(self):

        loader = PyPDFDirectoryLoader(self.folder_path)
        self.docs = loader.load()

        if os.path.exists(self.db_dir) and os.listdir(self.db_dir):
            print(f"--- [INFO] Loading existing ChromaDB from {self.db_dir} ---")
            return Chroma(
                persist_directory=self.db_dir, 
                embedding_function=self.embeddings
            )
        
        print(f"--- [INFO] Indexing new documents from {self.folder_path} ---")
        if not self.docs:
            raise ValueError(f"No PDFs found in {self.folder_path}. Check the path.")

        
        # # splitter:
        # print("--- [INFO] Initializing RecursiveCharacterTextSplitter ---")
        # splitter = RecursiveCharacterTextSplitter(
        #     chunk_size=2000, 
        #     chunk_overlap=300,
        #     add_start_index=True,
        #     # Specific separators to prioritize keeping paragraphs/tables together
        #     separators=["\n\n", "\n", " ", ""]
        # )

        # Commenting out SemanticChunker initialization to avoid excessive embedding calls and throttling issues with Bedrock. We will use RecursiveCharacterTextSplitter instead for this evaluation.
        print("--- [INFO] Initializing SemanticChunker ---")
        splitter = SemanticChunker(
            self.embeddings, 
            breakpoint_threshold_type="percentile"
        )
        
        print(f"--- [INFO] Splitting {len(self.docs)} documents into chunks ---")
        chunks = splitter.split_documents(self.docs)
        print(f"--- [INFO] Created {len(chunks)} chunks ---")

        print(f"--- [INFO] Initializing Chroma from documents ---")
        return Chroma.from_documents(
            documents=chunks, 
            embedding=self.embeddings, 
            persist_directory=self.db_dir
        )
    
    def get_retriever(self, top_k=15):
        ## HYBRID RETRIEVER (BM25 + Vector)

        print(f"\n--- [INFO] Creating hybrid retriever with top_k={top_k} ---")

        # 1. Get the existing Vector Retriever
        print(f"--- [INFO] Initializing Vector Retriever with top_k={top_k} ---")
        vector_retriever = self.vector_store.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
        
        # 2. Get all documents to initialize BM25
        print(f"--- [INFO] Initializing BM25 Retriever with {len(self.docs)} documents ---")
        bm25_retriever = BM25Retriever.from_documents(self.docs)
        bm25_retriever.k = top_k
        
        # 3. Create the Ensemble (Hybrid) Retriever
        # Weights [0.5, 0.5] means equal trust in keywords and semantics
        print(f"--- [INFO] Creating Ensemble Retriever ---")
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.5, 0.5] 
        )
        return ensemble_retriever

    def get_retriever_old(self, top_k: int = 15):
        print(f"--- [INFO] Creating retriever with top_k={top_k} ---")
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k}
        )