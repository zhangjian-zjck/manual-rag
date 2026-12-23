import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config

from pathlib import Path

if Path("chroma_db").exists():
    print("chroma_db　が既にあります。再実行すると重複登録されるため終了します。")
    print("作り直す場合は、chroma_db　フォルダを削除してから実行してください。")
    raise SystemExit

main_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(main_path)

documents = []
for pdf_path in sorted(Path("data").glob("*.pdf")):
    reader = PdfReader(str(pdf_path))
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": pdf_path.name, "page": page_number},
                )
            )

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(documents)
print(f"ページ数: {len(documents)} / チャンク数: {len(chunks)}")

embeddings_model = OpenAIEmbeddings(
    api_key=config.OPENAI_API_KEY, model="text-embedding-3-small"
)
vectors_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory="chroma_db",
)

print("chroma_dbに保存しました")
