from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage
import config

model = init_chat_model("gpt-4.1-mini",api_key=config.OPENAI_API_KEY,temperature=0.7)

system_msg = SystemMessage("あなたは翻訳アシスタントです。")
human_msg1 = HumanMessage("こんにちは。")
human_msg2 = HumanMessage("先ほどの挨拶を中国語に翻訳してください。")

message = [system_msg, human_msg1, human_msg2]
response = model.invoke(message)
print(response.content)
