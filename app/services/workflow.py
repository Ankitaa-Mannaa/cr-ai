from app.workflows.rag_with_pii import build_rag_graph

graph = build_rag_graph()

def run_workflow(query: str):
    return graph.run(input_text=query)
