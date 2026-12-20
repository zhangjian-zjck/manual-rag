import os

from fastapi import FastAPI
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

import config

main_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(main_path)

app = FastAPI()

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

class AskRequest(BaseModel):
    question: str

@app.post("/ask")
def ask(request:AskRequest):
    docs = vector_store.similarity_search(request.question,k=3)
    parts = []
    for doc in docs:
        header = "【出典:" + str(doc.metadata.get("source"))
        header += "p." + str(doc.metadata.get("page")) + "】"
        parts.append(header + "\n" + doc.page_content)
    document_snippet = "\n\n".join(parts)

    message = [
        SystemMessage(
            content="あなたは設備マニュアル検索アシスタントです。"
        "渡された文書の内容だけに基づいて日本語で答えてください。"
        "質問で設備が指定されている場合は、その設備の文書だけを使ってください。"
        "文書にないことは「分かりません」と答えてください。"
        ),
        HumanMessage(
            content="文書:\n" + document_snippet + "\n\n質問:" + request.question
        ),

    ]
    response = model.invoke(message)

    return {
        "answer":response.content,
        "sources":[
            {
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
            }
            for doc in docs
        ],
        }



