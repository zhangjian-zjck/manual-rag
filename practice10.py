from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

import config
import os

main_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(main_path)

pdf_path = "data/01_空圧プレス機AP-300_操作手順.pdf"

if  not os.path.exists(pdf_path):
    print("ファイルが見つかりません。")

#loader = PyPDFLoader(pdf_path)
reader = PdfReader(pdf_path)
full_text = ""
for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(full_text)
documents = [Document(page_content=chunk) for chunk in chunks]

embeddings_model = OpenAIEmbeddings(api_key=config.OPENAI_API_KEY,model="text-embedding-3-small")

vector_store = Chroma.from_documents(documents=documents, embedding=embeddings_model)

model = init_chat_model("gpt-4.1-mini",api_key=config.OPENAI_API_KEY)

def chatbot(question: str) -> str:
    retreived_docs = vector_store.similarity_search(question, k=3)

    document_snippet = "\n".join(doc.page_content for doc in retreived_docs)

    message = [
        {"role": "system", "content": "あなたはPDFの内容に基づいて質問に答えるアシスタントです。 "},
        {"role": "user", "content": f"以下は質問に関連して抜粋されたドキュメントです。:\n{document_snippet}"},
        {"role": "user", "content": f"質問:\n{question}"}
    ]
    response = model.invoke(message)

    return response.content, retreived_docs

if __name__ == "__main__":
    question = "AP-300の起動手順を教えてください。"
    answer, retreived_docs = chatbot(question)
    print("\n== チャットボットの回答 ===")
    print(answer)
    print("\n=== 参照されたドキュメント ===")
    for i, doc in enumerate(retreived_docs):
        print(f"\n--- ドキュメント {i+1} ---")
        print(doc.page_content)