from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
import config

model = init_chat_model("gpt-4.1-mini",api_key=config.OPENAI_API_KEY,temperature=0.7,max_tokens=500)

system_msg = SystemMessage("あなたは優秀なエンジニアです。")
human_msg = HumanMessage("pythonの有用性を教えてください。500字以内でお願いします。")

message = [system_msg, human_msg]
response = model.invoke(message)
print(response.content)
