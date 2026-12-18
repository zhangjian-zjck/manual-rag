from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.utils.math import cosine_similarity

import config

embedings_model = OpenAIEmbeddings(api_key=config.OPENAI_API_KEY,model="text-embedding-3-small")

documents = [
    Document(page_content = "AIは人工知能の略であり、コンピュータが人間のように学習を行う。"),
    Document(page_content = "機械学習はAIの一分野であり、データからパターンを学習する"),
    Document(page_content = "コーヒーはとても美味しい飲み物です。"),
    Document(page_content = "pythonは多用途なプログラミング言語です。")
]

db = Chroma.from_documents(documents, embedings_model)

query = "AIはどのように機能しています？"
query_embedding = embedings_model.embed_query(query)
result = db.similarity_search_by_vector(query_embedding, k=2)

for doc in result:
    doc_embedding = embedings_model.embed_query(doc.page_content)
    sim = cosine_similarity([query_embedding], [doc_embedding])[0][0]
    print(f"類似ドキュメント: {doc.page_content}")
    print(f"類似度: {sim}\n")
