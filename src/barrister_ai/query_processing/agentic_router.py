


import typing
from typing import Dict, Any, Literal, TypedDict, Final
from langgraph.graph import StateGraph, START, END
from barrister_ai.query_processing.classifier import IntentClassifier
from barrister_ai.agents.summarisation_agent import SummarisationAgent
from barrister_ai.agents.citation_agent import CitationValidationAgent
from barrister_ai.agents.precedent_agent import PrecedentSearchAgent
from barrister_ai.query_processing.domain_relevance_check import DomianRelevanceChecker

# Define the state shape that will be passed between nodes
# class AgentState(TypedDict):
#     rewritten_query: str
#     original_query: str  # Kept to track the history if rewritten
#     intent_result: str
#     result: str
#     metadata: Dict[str, Any]

class GraphState(TypedDict):
    original_query: str
    rewritten_query: str
    intent_result: dict[str, Any]
    final_result: dict[str, Any]
    validation_status: dict[str, Any]
    domain_relevance: str

MAX_RETRY: Final[int] = 2

# Nodes
INPUT_VALIDATION_NODE: Final[str] = "input_validation"
DOMAIN_RELEVANCE_NODE: Final[str] = "domain_relevance_checker"
QUERY_INTENT_NODE: Final[str] = "query_intent"
QUERTY_REWRITTER_NODE: Final[str] = "query_rewriter"
CITATION_VALIDATION_NODE: Final[str] = "citation_validation"
CASE_SUMMARIZATION_NODE: Final[str] = "case_summarization"
PRECEDENT_SEARCH_NODE: Final[str] = "precedent_search"
IRRELEVANT_QUERY_NODE: Final[str] = "irrelevant_query"
INVALID_QUERY_NODE: Final[str] = "invalid_query"

from typing import TypedDict, Optional


MAX_QUERY_LENGTH = 5000


def input_validation(query: str = ""):

    # 1. Check whether query exists
    if not query or not query.strip():
        return {
            "input_valid": False,
            "validation_error": "Please enter a legal query."
        }

    query = query.strip()

    # 2. Check minimum length
    if len(query) < 10:
        return {
            "input_valid": False,
            "validation_error": "Your query is too short. Please provide more details."
        }

    # 3. Check maximum length
    if len(query) > MAX_QUERY_LENGTH:
        return {
            "input_valid": False,
            "validation_error": "Query exceeds the maximum allowed length."
        }

    # 4. Check whether input contains usable characters
    if not any(char.isalnum() for char in query):
        return {
            "input_valid": False,
            "validation_error": "Please enter a meaningful text query."
        }

    return {
        "input_valid": True,
        "validation_error": None,
        "original_query": query
    }

class LegalAgenticWorkflow:

    def input_validation_node(self, state: GraphState) -> Dict[str, Any]:
        query = state["original_query"].strip()
        print(f"[Input_Validation] Validating query length & content...")
        return {"validation_status": input_validation(query= query)}

    # Conditional Router after Validation
    def route_after_validation(self, state: GraphState) -> Literal["domain_relevance_checker", "invalid_query"]:
        status = state["validation_status"]
        if status["input_valid"]:
            return DOMAIN_RELEVANCE_NODE
        else:
            return INVALID_QUERY_NODE

    # --- New 2. Domain Relevance Checker Node ---
    def domain_relevance_node(self, state: GraphState) -> Dict[str, Any]:
        query = state["original_query"].lower()
        print(f"[Domain_Relevance] Checking if query is related to law or legal cases...")
        # Simple mock domain filter
        # legal_keywords = ["court", "law", "case", "precedent", "summar", "cite", "citation", "brief", "judge", "legal", "dispute"]
        is_relevant = DomianRelevanceChecker().check_domain_relevance(query= query)
        return {"domain_relevance": {"relevant": is_relevant}}

    # Conditional Router after Domain Check
    def route_after_domain_check(self, state: GraphState) -> Literal["query_intent", "irrelevant_query"]:
        status = state["domain_relevance"]
        print(f"route_after_domain_check = {status}")
        if status["relevant"] == "IN_SCOPE":
            print("In scope")
            return QUERY_INTENT_NODE
        else:
            print("out of scope")
            return IRRELEVANT_QUERY_NODE

    # --- Query Intent Agent (Router Node) ---
    def query_intent_node(self, state: GraphState) -> Dict[str, Any]:
        query = state["original_query"].lower()
        print(f"[Query_Intent] Analyzing query: '{query}'")
        
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("query must be a non-empty string.")
        classifier = IntentClassifier()
        intent_result = classifier.classify(cleaned)
        print(f"[Query_Intent] Decided intent: {intent_result}")
        return {"intent_result": intent_result}

    # Conditional routing helper function
    def route_by_intent(self, state: GraphState) -> Literal["citation_validation", "case_summarization", "precedent_search", "query_rewriter"]:
        print(f"------- route_by_intent-------")
        intent = state["intent_result"]
        print(f" found intent = {intent}")
        confidence = intent["confidence"]
        if confidence >= .7:
            return intent["intent"].lower()
        else:
            return "query_rewriter"

    # --- 2. Query Rewriter Agent Node (New) ---
    def query_rewriter_node(self, state: GraphState) -> Dict[str, Any]:
        print(f"[Query_Rewriter] Query did not match any intent: '{state['original_query']}'")
        return {"Irrelevant -> End"}
        # # Here you would typically call an LLM to rewrite/clarify the query for better matching.
        # # For this demo, we mock-rewrite an unclear query to map to precedent search.
        # rewritten_query = "Find precedents related to: " + state["query"]
        # print(f"[Query_Rewriter] Rewrote query to: '{rewritten_query}'")
        # return {
        #     "query": rewritten_query,
        #     "original_query": state["query"]
        # }

    # --- 3. Citation Validation Agent Node ---
    def citation_validation_node(self, state: GraphState) -> Dict[str, Any]:
        print("[Citation_validation] Executing citation validation logic...")
        result = CitationValidationAgent().run(state["original_query"], state["intent_result"])
        return {"final_result": result}

    # --- 4. Case Summarization Agent Node ---
    def case_summarization_node(self, state: GraphState) -> Dict[str, Any]:
        print("[Case_summarization] Executing summarization logic...")
        result = SummarisationAgent().run(state["original_query"], state["intent_result"])
        return {"final_result": result}

    # --- 5. Precedent Search Agent Node ---
    def precedent_search_node(self, state: GraphState) -> Dict[str, Any]:
        print("[Precedent_search] Searching historical judgements...")
        result = PrecedentSearchAgent().run(state["original_query"], state["intent_result"])
        return {"final_result": result}

    def query_not_relevant(self, state: GraphState):
        print(f"\n[{state.get('iterations', 0)}] 🚫 IRRELEVANT QUERY DETECTED")
        msg = "Query not relevant."
        return {"final_result": {"status": "failed", "output": msg}}

    def query_not_valid(self, state: GraphState) -> Dict[str, Any]:
        print(f"\n❌ INVALID QUERY FORMAT")
        msg = f"Invalid input format: {state.get('validation_status', {}).get('reason', 'Unknown')}"
        return {"final_result": {"status": "failed", "output": msg}}

    def create_agentic_graph(self):
        # Initialize StateGraph
        workflow = StateGraph(GraphState)

        # Add nodes to graph
        workflow.add_node(INPUT_VALIDATION_NODE, self.input_validation_node)
        workflow.add_node(DOMAIN_RELEVANCE_NODE, self.domain_relevance_node)
        workflow.add_node(QUERY_INTENT_NODE, self.query_intent_node)
        workflow.add_node(QUERTY_REWRITTER_NODE, self.query_rewriter_node)
        workflow.add_node(CITATION_VALIDATION_NODE, self.citation_validation_node)
        workflow.add_node(CASE_SUMMARIZATION_NODE, self.case_summarization_node)
        workflow.add_node(PRECEDENT_SEARCH_NODE, self.precedent_search_node)
        workflow.add_node(IRRELEVANT_QUERY_NODE, self.query_not_relevant)
        workflow.add_node(INVALID_QUERY_NODE, self.query_not_valid)

        # Set the starting entry point
        workflow.add_edge(START, INPUT_VALIDATION_NODE)

        # Route from Input Validation
        workflow.add_conditional_edges(
            INPUT_VALIDATION_NODE,
            self.route_after_validation,
            {
                DOMAIN_RELEVANCE_NODE: DOMAIN_RELEVANCE_NODE,
                "invalid_query": INVALID_QUERY_NODE
            }
        )

        # Route from Domain Relevance Checker
        workflow.add_conditional_edges(
            DOMAIN_RELEVANCE_NODE,
            self.route_after_domain_check,
            {
                QUERY_INTENT_NODE: QUERY_INTENT_NODE,
                IRRELEVANT_QUERY_NODE: IRRELEVANT_QUERY_NODE
            }
        )

        # Add conditional edges from 'query_intent' based on router decisions
        workflow.add_conditional_edges(
            QUERY_INTENT_NODE,
            self.route_by_intent,
            {
                "citation_validation": CITATION_VALIDATION_NODE,
                "case_summarization": CASE_SUMMARIZATION_NODE,
                "precedent_search": PRECEDENT_SEARCH_NODE,
                "query_rewriter": QUERTY_REWRITTER_NODE,
                "Irrelevant -> End": IRRELEVANT_QUERY_NODE
            }
        )

        # Route from query_rewriter back to query_intent to re-evaluate the intent
        workflow.add_edge(QUERTY_REWRITTER_NODE, QUERY_INTENT_NODE)

        # Connect execution sub-agents to the terminal end of graph
        workflow.add_edge(CITATION_VALIDATION_NODE, END)
        workflow.add_edge(CASE_SUMMARIZATION_NODE, END)
        workflow.add_edge(PRECEDENT_SEARCH_NODE, END)
        workflow.add_edge(IRRELEVANT_QUERY_NODE, END)
        workflow.add_edge(INVALID_QUERY_NODE, END)
        # Compile the workflow
        self.app = workflow.compile()
        print("---- Agentic Workflow created ---")

    def process_query(self, query: str) -> dict[str, Any]:
        input_data = {
            "rewritten_query": "",
            "original_query": query,
            "intent_result": {},
            "final_result": {},
            "validation_status": {},
            "domain_relevance": {}

        }
        print("--- Starting Graph Run ---")
        self.create_agentic_graph()
        final_state = self.app.invoke(input_data)
        print(f"final state =  {final_state}")
        return final_state

# if __name__ == "__main__":
#     workflow = LegalAgenticWorkflow()
#     print(workflow.process_query(query="Find case summary"))