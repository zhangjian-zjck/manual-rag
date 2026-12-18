from langchain_openai import OpenAIEmbeddings
from langchain_community.utils.math import cosine_similarity

import config

embedings_model = OpenAIEmbeddings(api_key=config.OPENAI_API_KEY,model="text-embedding-3-small")

embedding1 = embedings_model.embed_query("AIはどのように機能しますか？")
embedding2 = embedings_model.embed_query("人工知能の仕組みを教えてください")
embedding3 = embedings_model.embed_query("今日は天気がいいですね")

similarity1_2 = cosine_similarity([embedding1], [embedding2])[0][0]
similarity1_3 = cosine_similarity([embedding1], [embedding3])[0][0]
similarity2_3 = cosine_similarity([embedding2], [embedding3])[0][0]

print(f"Embedding 1 と Embedding 2 の類似度: {similarity1_2}")
print(f"Embedding 1 と Embedding 3 の類似度: {similarity1_3}")
print(f"Embedding 2 と Embedding 3 の類似度: {similarity2_3}")
