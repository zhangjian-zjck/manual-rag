from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
import config

model = init_chat_model("gpt-4.1-mini",api_key=config.OPENAI_API_KEY)

system_msg = SystemMessage("あなたは優秀なエンジニアです。")
human_msg = HumanMessage("pythonとは何ですか?")

message = [system_msg, human_msg]
response = model.invoke(message)
print(response)
