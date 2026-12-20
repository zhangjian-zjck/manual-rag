import os

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import config

main_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(main_path)

embeddings_model = OpenAIEmbeddings(
    api_key=config.OPENAI_API_KEY,model="text-embedding-3-small"
)

vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings_model,
)

model = ChatOpenAI(
    api_key=config.OPENAI_API_KEY,model="gpt-4.1-mini",temperature=0
)

while True:
    question=input("質問を入力してください（終了はq）:")
    if question.strip().lower()=="q":
        break

    docs = vector_store.similarity_search(question,k=3)
    document_snippet = "\n\n".join(
        f"[{doc.metadata.get('source')}]\n{doc.page_content}" for doc in docs
    )
    message = [
        SystemMessage(
            content="あなたは設備マニュアル検索アシスタントです。"
        "渡された文書の内容だけに基づいて日本語で答えてください。"
        "文書にないことは「分かりません」と答えてください。"
        "対象外の設備は使わないでください。"
        ),
        HumanMessage(
            content=f"文書:\n{document_snippet}\n\n質問:{question}"
        ),

    ]
    response = model.invoke(message)
    print(response.content)
    print("出典")
    for doc in docs:
        print(f"-{doc.metadata.get('source')}p.{doc.metadata.get('page')}")
    print()


