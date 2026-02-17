## The Self-Correcting LangGraph

from typing import TypedDict, Annotated, List, Literal, Sequence
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.documents import Document
import boto3
import os

from langchain_core.messages import AIMessage
from IPython.display import Image, display

import boto3
from botocore.config import Config
from langchain_aws import ChatBedrock

from time import sleep 

# Define the shared state for the Agentic Workflow
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], "The conversation history"]
    retrieved_docs: List[Document]
    final_context: str
    retry_count: int
    correction_feedback: str
    route: str  # "rag", "direct", or "clarify"

class LeadershipAgent:
    
    # Inside LeadershipAgent.__init__
    def __init__(self, retriever):
        self.retriever = retriever
        
        # Explicit Boto3 Client for LLM
        print("\n--- [INFO] Initializing Bedrock Runtime Client for LLM ---")
        bedrock_runtime = boto3.client(
            service_name="bedrock-runtime",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
        # print("--- [INFO] Bedrock Runtime Client Initialized ---")

        print("--- [INFO] Initializing ChatBedrockConverse ---")
        self.thinking_params= {
            "thinking": {
                # `temperature` may only be set to 1 when thinking is enabled.
                "type": "enabled",
                "budget_tokens": 2000
            }
        }
        # 1. Create a custom botocore config
        self.custom_config = Config(
            read_timeout=300,       # Increase from default 60 to 300 seconds
            connect_timeout=60,    # Connection attempt timeout
            retries={"max_attempts": 3} # Optional: retry on transient errors
        )
        self.llm = ChatBedrockConverse(
            # Using the full ARN
            model_id="arn:aws:bedrock:us-east-1:701879548597:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            client=bedrock_runtime, # Pass the explicit client here
            temperature=1, # `temperature` may only be set to 1 when thinking is enabled.
            provider="anthropic",
            base_model_id="anthropic.claude-sonnet-4-5-20250929-v1:0",
            additional_model_request_fields=self.thinking_params,
            config=self.custom_config
        )
        # print("--- [INFO] ChatBedrockConverse Initialized ---")

        print("--- [INFO] Initializing MemorySaver ---")
        self.memory = MemorySaver()
        # print("--- [INFO] MemorySaver Initialized ---")

        print("--- [INFO] Initializing StateGraph ---")
        self.graph = self._build_graph()
        # print("--- [INFO] StateGraph Initialized ---")


    def _build_graph(self):

        builder = StateGraph(AgentState)
        print("--- [INFO] StateGraph Builder Initialized ---")

        print("--- [INFO] Defining StateGraph Nodes ---")
        # Define the nodes of the agentic flow
        builder.add_node("guardrail", self.guardrail_node)
        builder.add_node("router", self.router_node)
        builder.add_node("expand_query", self.expand_query_node)
        builder.add_node("retrieve", self.retrieve_node)
        builder.add_node("rerank", self.rerank_node)
        builder.add_node("generate", self.generate_node)
        builder.add_node("verify", self.verify_node)
        builder.add_node("synthesize", self.synthesize_decision_node)
        # print("--- [INFO] StateGraph Nodes Defined ---")

        # Define the path
        print("\n--- [INFO] Defining StateGraph Edges ---")

        ## Add Conditional Routing from the START:
        # 1. Guardrail Check
        builder.add_edge(START, "guardrail")
        # builder.add_edge(START, "router")

        # Conditional edge to check if we proceed or stop
        builder.add_conditional_edges(
            "guardrail",
            lambda x: x["route"],
            {
                "AUTHORIZED": "router",
                "BLOCKED": END  # Kill the process if off-topic
            }
        )

        # Decision point after Routing
        builder.add_conditional_edges(
            "router",
            lambda x: x["route"].lower(), # Decision function
            {
                "rag": "expand_query",      # Proceed to full pipeline
                "direct": "generate",       # Skip retrieval/rerank
                "clarify": "generate"       # Go to generate to ask for more info
            }
        )

        # The RAG Pipeline sequence
        builder.add_edge("expand_query", "retrieve")
        builder.add_edge("retrieve", "rerank")
        builder.add_edge("rerank", "generate")
        builder.add_edge("generate", "verify")
        # print("--- [INFO] StateGraph Edges Defined ---")

        print("--- [INFO] Defining StateGraph Conditional Edges ---")
        # Self-correction logic: retry or end
        builder.add_conditional_edges(
            "verify",
            self._decide_next_step,
            {
                "retry": "generate",
                "strategic_synthesis": "synthesize", # Path for complex questions: 
                "finish": END
            }
        )
        builder.add_edge("synthesize", END)
        # print("--- [INFO] StateGraph Conditional Edges Defined ---")

        self.graph = builder.compile(checkpointer=self.memory)
        
        try:
            print("--- [INFO] Displaying StateGraph ---")
            display(Image(self.graph.get_graph().draw_mermaid_png()))
        except Exception:
            # This requires some extra dependencies (pygraphviz or mermaid.ink API)
            print("Could not display graph. Ensure you have the required dependencies.")

        # 2. To save it as a file
        print("--- [INFO] Saving StateGraph visualization to graph_workflow.png ---")
        with open("graph_workflow.png", "wb") as f:
            f.write(self.graph.get_graph().draw_mermaid_png())

        return self.graph


    # --- Node Implementations ---

    def retrieve_node(self, state: AgentState):
        """Fetches documents for all expanded queries and deduplicates them."""


        queries = state.get("expanded_queries", [state['messages'][-1].content])
        all_docs = []

        print("--- [INFO] Retrieving Documents ---")
        for q in queries:
            # Each query gets its own retrieval pass
            docs = self.retriever.invoke(q)
            all_docs.extend(docs)
        
        # Deduplicate based on page content to avoid sending the same text to the Reranker
        unique_docs = {d.page_content: d for d in all_docs}.values()

        # Sort or slice to your top 15-20 candidates
        return {"retrieved_docs": list(unique_docs)[:20], "retry_count": 0}
    
        # query = state['messages'][-1].content
        # docs = self.retriever.invoke(query)
        # # print("--- [INFO] Documents Retrieved ---")
        # return {"retrieved_docs": docs, "retry_count": 0}


    def rerank_node(self, state: AgentState):
        print("--- [INFO] Reranking Documents ---")
        """Claude 4.5 filters the 15 results to the most impactful 5."""
        query = state['messages'][-1].content
        docs = state['retrieved_docs']
        
        doc_list = "\n".join([f"ID {i}: {d.page_content[:300]}..." for i, d in enumerate(docs)])
        prompt = f"Question: {query}\n\nCandidate Docs:\n{doc_list}\n\nSelect IDs of the 5 most relevant documents for a factual answer. Return IDs ONLY (e.g., 0,2,5)."

        sleep(5)
        print("--- [INFO] Prompting LLM for Reranking ---")
        res = self.llm.invoke([HumanMessage(content=prompt)])
        # print(f"--- [INFO] Reranking Result: {res.content} ---")

        res_text = self._get_text_content(res.content)

        try:
            # Parse IDs from the cleaned text
            ids = [int(i.strip()) for i in res_text.split(",") if i.strip().isdigit()]
            selected_docs = [docs[i].page_content for i in ids if i < len(docs)]
            # print(f"--- [INFO] Selected Docs: {selected_docs} ---")

            # Safety fallback if model didn't return valid IDs
            if not selected_docs:
                selected_docs = [d.page_content for d in docs[:5]]
        except:
            selected_docs = [d.page_content for d in docs[:5]] # Fallback
            print("--- [INFO] Reranking Fallback Triggered ---")

        # print(f"--- [INFO] Final Context: {selected_docs} ---")
        return {"final_context": "\n\n".join(selected_docs)}


    def generate_node(self, state: AgentState):
        """Generates grounded responses for RAG, or direct responses for general queries."""

        route = state.get("route", "RAG")
        messages = list(state['messages'])

        # --- Route-Specific System Prompts ---
        if route == "DIRECT":
            sys_msg = "You are a Senior AI Leadership Assistant. Answer the user directly and concisely."  
        elif route == "CLARIFY":
            sys_msg = (
                "The user's query is too vague or short. Politely ask for more "
                "details so you can better assist them with company leadership data."
            )
        else:   # RAG Route
            context = state.get('final_context', 'No context available.')
            feedback = state.get("correction_feedback", "")
            
            # sys_msg = f"You are a Senior AI Leadership Assistant. Use this context: {context}\n"
            sys_msg = f"""You are a Senior AI Leadership Assistant. 
            Use the following context to answer the user: {context}

            If a total is not explicitly stated in the text, provide the breakdown of the components (e.g., monthly totals) rather than calculating a final sum yourself, to avoid being flagged for hallucination.

            ### MANDATORY OUTPUT FORMAT:
            1. **SECTION HEADER**: Start with the relevant report section (e.g., 'Section: Management’s Discussion & Analysis').
            2. **DETAILED REPORT**: Provide a professional natural language summary.
            3. **DATA POINTS**: Use bullet points for specific numbers.
            4. **SOURCE CITING**: Every factual claim MUST be followed by based on the context.

            If feedback is provided, correct the previous attempt: {feedback}
            """
            
            # if feedback and feedback != "PASSED":
            #     # print(f"--- [INFO] Previous Feedback: {feedback} ---")
            #     # print(f"--- [INFO] Current Context: {context} ---")
            #     # print(f"--- [INFO] System Message: {sys_msg} ---")
            #     sys_msg += f"\nNote: Your previous answer was flagged for improvement: {feedback}. Please correct it."
                
        messages = [SystemMessage(content=sys_msg)] + messages
        # print(f"--- [INFO] Messages for LLM: {messages} ---")
        sleep(5)
        print("\n\n--- [INFO] Generating Structured NL Response ---")
        response = self.llm.invoke(messages)
        # print(f"--- [INFO] LLM Response: {response} ---")
        return {"messages": [response]}


    def verify_node_old(self, state: AgentState):
        """Self-Correction Node: Verifies if the answer is grounded in context."""
        print("\n\n--- [INFO] Verifying Answer ---")
        answer_raw = state['messages'][-1].content
        context = state['final_context']
        
        if isinstance(answer_raw, list):
            ## Extract the text from the block where type is 'text'
            answer = "".join([block['text'] for block in answer_raw if block.get('type') == 'text'])
        else:
            answer = answer_raw

        prompt = f"Context: {context}\n\nAnswer: {answer}\n\nIs this answer factually accurate based ONLY on the context? Reply 'YES' or provide correction feedback."
        sleep(5)
        print(f"--- [INFO] Prompting LLM for Verification ---")
        res = self.llm.invoke([HumanMessage(content=prompt)])
        # print(f"--- [INFO] LLM Response: {res.content} ---")

        res_content = res.content
        if isinstance(res_content, list):
            res_text = "".join([block['text'] for block in res_content if block.get('type') == 'text'])
        else:
            res_text = res_content
        
        if "YES" in res_text.upper():
            print(f"--- [INFO] Verification Result: PASSED ---")
            return {"correction_feedback": "PASSED"}
        else:
            print(f"--- [INFO] Verification Result: FAILED ---")
            print(f"--- [INFO] Correction Feedback: {res.content} ---")
            return {
                "correction_feedback": res_text,
                "retry_count": state.get("retry_count", 0) + 1
            }


    def verify_node(self, state: AgentState):
        """
        Self-Correction Node: Performs a dual-grade for 
        Faithfulness (Hallucination) and Answer Relevance.
        """
        print("\n--- [INFO] Verifying Answer: Hallucination & Relevance Check ---")

        # 1. Safely extract the answer (the LAST message)
        if not state['messages']:
            return {"correction_feedback": "ERROR: No messages found"}
        
        # 1. Extract clean text using helper function for BOTH answer and query
        answer = self._get_text_content(state['messages'][-1].content)
        context = state.get('final_context', "NO CONTEXT provided.")
        # The user's original query is the first message in the state
        user_query = self._get_text_content(state['messages'][0].content)

        if not answer:
            for m in reversed(state['messages']):
                if isinstance(m, (AIMessage, BaseMessage)):
                    answer = self._get_text_content(m.content)
                    if answer: break

        # Defensive check: If either is empty, the LLM will complain
        if not answer or not user_query:
            print("--- [ERROR] Answer or Query missing from state! ---")
            return {"correction_feedback": "RETRY: Missing input data for verification."}

        # --- STEP 1: Hallucination Grader (Faithfulness) ---
        # Goal: Ensure the LLM stays strictly within the provided PDF data.
        h_prompt = f"""
        FACTS: {context}
        ANSWER: {answer}
        
        Is the answer strictly grounded in the facts?

        Reply 'YES' or 'NO' with feedback.
        """
        
        sleep(5)
        print("--- [INFO] Step 1: Checking for Hallucinations (Faithfulness) ---")
        h_res = self.llm.invoke([HumanMessage(content=h_prompt)])
        h_text = self._get_text_content(h_res.content)
        is_faithful = "YES" in h_text.upper()

        # --- STEP 2: Relevance Grader (Answer Relevancy) ---
        # Goal: Ensure the answer actually addresses the user's specific intent.
        r_prompt = f"""
        USER QUESTION: {user_query}
        ANSWER: {answer}
        
        Does this answer the user's question effectively and directly? 
        Reply 'YES' if it is a sufficient answer. 
        Reply 'NO' and provide feedback if it is vague, incorrect, or off-topic.
        """
        
        sleep(5)
        print("--- [INFO] Step 2: Checking Answer Relevancy ---")
        r_res = self.llm.invoke([HumanMessage(content=r_prompt)])
        r_text = self._get_text_content(r_res.content)
        is_relevant = "YES" in r_text.upper()

        # --- FINAL LOGIC GATE ---
        if is_faithful and is_relevant:
            print("--- [INFO] Verification: PASSED ---")
            return {"correction_feedback": "PASSED"}
        else:
            # Construct granular feedback to help the 'generate' node improve on retry
            feedback_parts = []
            if not is_faithful:
                feedback_parts.append(f"Hallucination Issue: {h_text}")
            if not is_relevant:
                feedback_parts.append(f"Relevance Issue: {r_text}")
            
            # IMPROVEMENT: Add a mandatory instruction to cite sources on retry
            combined_feedback = " | ".join(feedback_parts)
            combined_feedback += " PLEASE ENSURE YOU CITE SPECIFIC QUOTES/PAGES FROM THE CONTEXT TO IMPROVE CONFIDENCE."
            
            print(f"--- [INFO] Verification: FAILED ---")
            print(f"--- [FEEDBACK] {combined_feedback}")
            
            return {
                "correction_feedback": combined_feedback,
                "retry_count": state.get("retry_count", 0) + 1
            }
        

    def _decide_next_step(self, state: AgentState):
        # If we didn't use RAG, we don't need to verify/retry
        # 1. Handle non-RAG routes (Greetings/Clarifications)
        if state["route"] in ["DIRECT", "CLARIFY"]:
            return "finish"
        
        # 2. Check if we need to RETRY (Correction Loop)
        # We only move forward if it PASSED or we hit the retry limit
        print(f"\n\n--- [INFO] Deciding Next Step ---")

        # print("--- [INFO] Checking if a RETRY is required or we can FINISH ---")
        # if state["correction_feedback"] == "PASSED" or state["retry_count"] >= 2:
        #     print(f"--- [INFO] Finalizing Response ---")
        #     print(f"--- [INFO] RETRY is not required... FINISH ---")
        #     return "finish"
        # print(f"--- [INFO] Retrying Generation (Retry Count: {state.get('retry_count', 0)}) ---")
        # return "retry"

        if state["correction_feedback"] != "PASSED" and state["retry_count"] < 2:
            print(f"--- [INFO] Verification FAILED. Retrying (Count: {state.get('retry_count', 0)}) ---")
            return "retry"

        # 3. TASK 2 UPGRADE: Strategic Analysis Check
        # If the answer is verified/ready, check if it needs professional synthesis
        raw_query = state['messages'][0].content
        query_text = self._get_text_content(raw_query).lower()

        strategic_keywords = ["strategy", "pivot", "recommend", "should we", "improve", "forecast", "opportunity"]
        
        if any(word in query_text for word in strategic_keywords):
            print(f"--- [INFO] Strategic Query Detected. Moving to Synthesis Node. ---")
            return "strategic_synthesis"

        # 4. Standard Finish
        print(f"--- [INFO] Finalizing Response... FINISH ---")
        return "finish"

    def _get_text_content_old(self, msg_content):
        """Helper to extract text from potential multi-block content."""
        if isinstance(msg_content, list):
            return "".join([block.get('text', '') for block in msg_content if block.get('type') == 'text'])
        return msg_content

    def _get_text_content(self, msg_content):
        """Robustly extracts text from diverse LangChain/Bedrock message formats."""
        if not msg_content:
            return ""
        if isinstance(msg_content, str):
            return msg_content
        if isinstance(msg_content, list):
            # Handle cases where Bedrock returns a list of content blocks
            text_parts = []
            for block in msg_content:
                if isinstance(block, dict):
                    if 'text' in block:
                        text_parts.append(block['text'])
                    elif 'thinking' in block: # Skip thinking tokens for the verifier
                        continue
                elif hasattr(block, 'text'):
                    text_parts.append(block.text)
            return "".join(text_parts)
        return str(msg_content)


    def ask(self, query: str, thread_id: str):
        print("="*100)
        print(f"\n\n--- [INFO] Processing NL Inquiry: {query} ---")
        config = {"configurable": {"thread_id": thread_id}}

        # invoke the graph
        final_state = self.graph.invoke({"messages": [HumanMessage(content=query)]}, config=config)
        final_msg = final_state["messages"][-1].content
        return self._get_text_content(final_msg)


    def router_node(self, state: AgentState):
        """Classifies user intent to save resources."""

        print(f"\n\n--- [INFO] Routing User Query ---")
        query = state['messages'][-1].content
        
        # We use a faster model for this simple logic
        router_llm = ChatBedrockConverse(
            model_id="us.anthropic.claude-3-5-haiku-20241022-v1:0",
            region_name="us-east-1",
            temperature=0
        )
        
        prompt = f"""Analyze the user query and classify it into ONE category:
        1. 'DIRECT': For greetings (hello, hi), pleasantries, or general knowledge Claude already knows.
        2. 'RAG': For specific questions about leadership, company policies, or PDF data.
        3. 'CLARIFY': If the query is too short (e.g., "Tell me more") or nonsensical.

        Query: {query}
        Classification (one word only):"""

        # print("--- [INFO] Router LLM Prompt ---")
        print("--- [INFO] Analysing the user query and checking if it requires RAG over documents or it can be handled directly. ---")
        sleep(5)
        response = router_llm.invoke([HumanMessage(content=prompt)])
        classification = response.content.strip().upper()
        print(f"--- [INFO] Router LLM Classification: {classification} ---")

        # Simple fallback incase LLM fails to classify
        if classification not in ["RAG", "DIRECT", "CLARIFY"]:
            classification = "RAG"
            
        return {"route": classification}
    

    def expand_query_node(self, state: AgentState):
        """Generates 3 variations of the user query to improve retrieval recall."""

        print("--- [INFO] Expanding User Query ---")
        query = state['messages'][-1].content
        
        prompt = f"""You are an AI Search Optimizer. Your goal is to rewrite the user's query 
        into 3 different versions to capture different aspects of the same intent.
        
        Original Query: {query}
        
        Provide 3 versions, one per line. Do not include numbers or bullet points."""

        sleep(5)
        res = self.llm.invoke([HumanMessage(content=prompt)])
        # print(f"type(res.content) : {type(res.content)}")
        # print(f"res.content : {res.content}")

        res_text = self._get_text_content(res.content)

        # Split the response into a list of queries
        queries = [q.strip() for q in res_text.split("\n") if q.strip()]
        print(f"queries :\n{queries}")
        
        # We add the original query to the list just in case
        queries.append(query)
        
        return {"expanded_queries": queries}
    

    def synthesize_decision_node(self, state: AgentState):
        """
        Final node for strategic questions. Converts facts into 
        Actionable Insights (SWOT, Recommendations, Risks).
        Advanced Task 2 Node: Converts researched facts into 
        strategic business recommendations with MANDATORY source citations.
        """

        print("--- [INFO] Synthesizing Strategic Decision with Citations ---")
        answer = self._get_text_content(state['messages'][-1].content)
        query = self._get_text_content(state['messages'][0].content)
        
        prompt = f"""
        You are a Senior Strategic Consultant reporting to the CEO. Based on the researched facts provided, 
        synthesize a professional Decision-Support Briefing.
        
        USER STRATEGIC QUESTION: {query}
        RESEARCHED DATA: {answer}
        
        Your response MUST follow this Professional Section format:
        1. **Section: Executive Strategic Summary**
        (A high-level takeaway of the recommendation)

        2. **Section: Evidence-Based SWOT Analysis**
        - Strengths, Weaknesses, Opportunities, Threats. MUST include for every observation.

        3. **Section: Strategic Recommendation & Risk Mitigation**
        (Actionable path forward with specific citations from the report sections)

        4. **Confidence Score**: 1-10 based on how well the documents support this specific path.
        """
        
        sleep(5)
        res = self.llm.invoke([HumanMessage(content=prompt)])
        return {"messages": [res]}


    def guardrail_node(self, state: AgentState):
        """
        LLM-based Safety Guardrail: Ensures the query is aligned with 
        Company Performance or Strategic Decision Making.
        """

        print("--- [INFO] Applying LLM Guardrail: Mission Alignment Check ---")
        query = self._get_text_content(state['messages'][0].content)

        prompt = f"""
        You are a Security Gatekeeper for an Executive AI Assistant. 
        The Assistant is ONLY authorized to handle:
        1. Questions about company status, performance, and internal data.
        2. Strategic research and decision-making support.

        USER QUERY: "{query}"

        Is this query related to corporate performance, company data, or business strategy?
        - If YES, respond ONLY with the word 'AUTHORIZED'.
        - If NO (e.g., personal questions, general trivia, off-topic requests, or harmful intent), 
        respond with 'BLOCKED' followed by a short explanation of why.
        """

        sleep(5)
        # Use a fast model like Claude 3.5 Haiku for guardrails to save latency
        res = self.llm.invoke([HumanMessage(content=prompt)])
        decision = self._get_text_content(res.content).upper()

        if "BLOCKED" in decision:
            reason = decision.replace("BLOCKED", "").strip()
            return {
                "messages": [AIMessage(content=f"⚠️ Access Denied: {reason}")], 
                "route": "BLOCKED"
            }
        
        if "AUTHORIZED" in decision:
            return {"route": "AUTHORIZED"}