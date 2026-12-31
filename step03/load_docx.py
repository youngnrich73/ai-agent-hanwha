# step03/load_docx.py — 2장: Word(DOCX) 파일 읽기
from app.rag.docx_loader import DOCXLoader

docs = DOCXLoader("data/docs/alab_rules.docx").load()

print("Document 개수:", len(docs))
print("메타데이터:", docs[0].metadata)
text = docs[0].page_content
print("글자 수:", len(text))
start = text.find("제27조")
print("\n제27조 부근:\n", text[start:start + 400])
