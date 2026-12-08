"""Picky: why-not provenance for retrieval-augmented generation pipelines.

``rag_audit.whynot`` is the evaluated engine (its source hash is recorded in every experiment manifest);
``rag_audit.grounding`` and ``rag_audit.controls`` implement the counterfactual controls;
``rag_audit.providers`` is the budget-gated client for paid model calls;
``rag_audit.demo_llm``, ``rag_audit.demo_index`` and ``rag_audit.demo_scenarios`` support the demonstration.
The package name is historical and kept so that the recorded source hashes stay valid.
"""
