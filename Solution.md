📂 Project: Adobe Leadership Strategic AI Agent

Candidate: Jayaprakash Modem
Focus: Hybrid RAG + Agentic Self-Correction + Strategic Synthesis

1. Solution Overview

The solution is an Agentic Decision Support System designed to move beyond traditional Q&A. While Task 1 addresses factual retrieval from Adobe's(Here I am using Adobe's Annual and Quarterly reports for FY2025) financial and strategic documents, Task 2 evolves the system into an autonomous consultant that synthesizes disparate data points into strategic briefings (SWOT, Risk Mitigation, and Recommendations).

2. Core Assumptions

To build this autonomously, I made the following strategic assumptions:

    - Non-Linear Inquiry: Strategic questions (e.g., "Should we pivot?") cannot be answered with a single search. I assume the system must perform Multi-Query Expansion to look at risks and opportunities simultaneously.

    - Trust over Speed: In a leadership context, a fast wrong answer is worse than a slow right one. I assume a Self-Correction (Verify) loop is mandatory to prevent hallucinations in financial reporting.

    - Executive Persona: I assume the output for strategic queries should follow a "Consulting Framework" (SWOT/Confidence Scores) rather than conversational prose to facilitate faster decision-making.

3. Technical Architecture Breakdown

    - Langgraph workflow saved as an image with the name "graph_workflow.png" in the current directory, please check.

    - The Intent Router: Uses an LLM to classify if a query is a greeting, a factual lookup, or a strategic request. This optimizes token usage and response latency.

    - Hybrid Retrieval Engine: Combines BM25 (Keyword) for exact financial figures (e.g., "Non-operating income") and Vector Search (Semantic) for abstract themes (e.g., "Future growth drivers").

    - Self-Correction (Self-RAG): Implements a "Reflection" pattern where a separate LLM process grades the generated answer for faithfulness to the provided Adobe PDFs. If it fails, it triggers an autonomous retry with specific feedback.

    - The Synthesis Layer (Task 2): When the agent detects a "Decision" intent, it activates a specialized node that gathers all retrieved facts and applies business logic to generate a SWOT analysis and strategic path forward.

4. Validation Strategy

Since Adobe isn't providing a fixed metric, I've implemented a Three-Tier Validation Set:

    - Fact-Check Bench (Task 1): A set of 20 questions with known "Ground Truth" answers from the FY2025 report (e.g., Specific revenue numbers, share counts).

    - Strategic Alignment Test (Task 2): Evaluating the agent’s ability to identify the "Value-based pricing" shift mentioned by David Wadhwani and connect it to margin risks.

    - The "Guardrail" Stress Test: Attempting to force the agent off-topic (e.g., asking for non-business advice) to verify the Security Node's effectiveness.

5. Future Scalability (The "Evolution" Path)

    - Tool Use: The next phase would allow the agent to call an "External Market API" to compare Adobe’s internal reports against real-time competitor data (Microsoft/Canva).

    - Long-Term Memory: Implementing a "Strategy Ledger" where the agent remembers past decisions and tracks their success over time.

