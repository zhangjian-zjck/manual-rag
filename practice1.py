import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
import config

load_dotenv()

model = init_chat_model("gpt-4.1-mini",api_key=config.OPENAI_API_KEY)

response = model.invoke("why do parrots have colorful feathers?")
print(response)