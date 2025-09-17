from langgraph.graph import Graph
from app.services import pii_service, coref_service, anonymizer, retriever, generator

def build_rag_graph():
    g = Graph()
    g.add_node("pii", pii_service.detect_pii)
    g.add_node("coref", coref_service.resolve_coref)
    g.add_node("anon", anonymizer.anonymize_text)
    g.add_node("retr", retriever.query_index)
    g.add_node("gen", generator.generate_response)

    g.add_edge("pii", "coref")
    g.add_edge("coref", "anon")
    g.add_edge("anon", "retr")
    g.add_edge("retr", "gen")

    return g