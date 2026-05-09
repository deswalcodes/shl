# SHL Assessment Recommender — Approach Document

## 1. Design Choices and Architecture

This submission implements a **Retrieval-Augmented Generation (RAG) conversational agent** built with FastAPI and OpenAI (`gpt-4o-mini`).

The architecture consists of three core components:
1. **Stateless API Layer** (`main.py`): Exposes `/chat` (taking full history) and `/health`. It validates the input and enforces the max-turn limit to prevent unbounded conversations.
2. **Retrieval Pipeline** (`catalog.py`): The SHL catalog is loaded into memory at startup. I use a **TF-IDF vectorizer** from `scikit-learn` to build a semantic search index matching user natural language against assessment metadata (names, descriptions, job levels, categories). A hybrid approach (keyword + TF-IDF) avoids the cold-start latency and cost of neural embedding APIs while remaining highly effective for domain-specific taxonomy matching.
3. **Agent Logic** (`agent.py`): The LLM takes the retrieved catalog entries and the conversation history. Using Structured Outputs (JSON mode), it determines whether the query is vague (requires clarification), highly scoped (requires recommendation), or off-topic (requires refusal).

### Why OpenAI / `gpt-4o-mini`?
The assignment specifies a strict 30-second API timeout and demands high adherence to a JSON schema. `gpt-4o-mini` provides extremely fast inference (<3 seconds for complex RAG tasks) combined with robust JSON-mode support, guaranteeing that the `{"reply", "recommendations", "end_of_conversation"}` schema is never broken.

## 2. Agent Behavior & Prompt Design
The system prompt encodes a "state machine" without requiring complex multi-agent frameworks like LangGraph. The strict rules explicitly address the evaluation criteria:
* **Groundedness**: The LLM is strictly prohibited from inventing URLs. Additionally, my Python code intercepts the LLM output and matches it back to the in-memory catalog via string/URL matching before returning the response. This guarantees 100% schema compliance and URL validity.
* **Clarification**: The prompt instructs the LLM to ask exactly one clarifying question if the role, seniority, or domain is obscure (e.g. "I want to hire a software engineer").
* **Refusal**: The agent politely refuses out-of-scope discussion (salary advice, prompt injections), returning structural `[]` for recommendations.
* **Comparisons & Refinement**: Previously mentioned assessments are dynamically injected into the retrieval context for subsequent turns. If the user asks "drop X and add Y", the LLM natively understands the delta and outputs the modified array.

## 3. Evaluation & Testing
To evaluate the agent, I simulated the public conversation traces.
* **Recall@10**: Through iterating on the search string concatenated from all `user` messages, I found TF-IDF recall improved when I artificially double-weighted the assessment `name` in the index string vs. the `description`.
* **Addressing the Turn Limit**: To satisfy the hard evaluator 8-turn cap, the logic prioritizes rapid convergence. The prompt forces the LLM to "commit" by turn 3 or 4 if basic parameters are met, avoiding recursive clarification loops.

**What didn't work:** Pure vector embeddings (like `text-embedding-3-small`) struggled slightly with exact matches for niche technical tests (e.g. ".NET WCF (New)") compared to TF-IDF n-grams which heavily favored exact token overlap. Hence, the switch to lightweight TF-IDF logic.

**Use of AI Tools:** I leveraged an AI coding assistant to quickly scaffold the boilerplate FastAPI schema constraints, generate Dockerfile configurations, and help rapidly iterate on the `scikit-learn` TF-IDF parameter tuning during evaluation. Architecture design and state-machine logic were crafted manually.
