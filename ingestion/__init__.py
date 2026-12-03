"""Dev A: ingestion & parsing for hierarchical RAG.

Flow: validate -> normalize to PDF -> Docling -> page check -> split into
text / tables / images -> save artifacts + parsed.json (the contract for Dev B).
"""
