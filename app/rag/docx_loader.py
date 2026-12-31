# app/rag/docx_loader.py
from pathlib import Path

from docx import Document as WordFile
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document


def _table_to_text(table: Table) -> str:
    """표 한 줄을 ' | '로 이어 붙인다. 병합된 칸이 만드는 중복은 한 번만 남긴다."""
    lines = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = cell.text.strip()
            if not cells or cells[-1] != text:
                cells.append(text)
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


class DOCXLoader:
    """Word(.docx) 파일을 읽어 Document 1개로 돌려준다. 본문 문단과 표를 문서 순서대로 담는다."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> list[Document]:
        word = WordFile(self.path)
        parts: list[str] = []
        for block in word.iter_inner_content():  # 문단과 표를 문서에 나온 순서로 돌려준다
            if isinstance(block, Paragraph):
                text = block.text.strip()
            else:
                text = _table_to_text(block)
            if text:
                parts.append(text)
        return [Document(page_content="\n".join(parts), metadata={"source": self.path.as_posix()})]
