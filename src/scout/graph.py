"""Graph wiring: ``build_graph(checkpointer, store)`` returns the compiled LangGraph.

Why: nodes stay plain functions; all routing (clarify loop, broaden loop, batch fan-out)
is declared here so control flow can be read in one file."""
