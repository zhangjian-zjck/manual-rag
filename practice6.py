from langchain_community.document_loaders import PyPDFLoader
import os


main_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(main_path)

pdf_path = "data/01_空圧プレス機AP-300_操作手順.pdf"

if  not os.path.exists(pdf_path):
    print("ファイルが見つかりません。")

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"ドキュメント数:{len(documents)}")
if documents:
    print(f"最初のドキュメントの内容:\n{documents[0].page_content[:500]}")