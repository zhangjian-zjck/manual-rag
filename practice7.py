from langchain_community.document_loaders import PyPDFLoader
from langchain.chat_models import init_chat_model
import config
import os

main_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(main_path)

pdf_path = "data/01_空圧プレス機AP-300_操作手順.pdf"

if  not os.path.exists(pdf_path):
    print("ファイルが見つかりません。")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

full_text = "\n".join([doc.page_content for doc in documents])

model = init_chat_model("gpt-4.1-mini",api_key=config.OPENAI_API_KEY)

def chatbot(question: str) -> str:
    message = [
        {"role": "system", "content": "あなたはPDFの内容に基づいて質問に答えるアシスタントです。 "},
        {"role": "user", "content": f"以下はPDFの全文です。:\n{full_text}"},
        {"role": "user", "content": f"質問:\n{question}"}
    ]
    response = model.invoke(message)

    return response.content

if __name__ == "__main__":
    question = "AP-300の起動手順を教えてください。"
    answer = chatbot(question)
    print("質問:", question)
    print("回答:", answer)

