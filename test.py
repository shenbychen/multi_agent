# ''''----------------day 3 文件操作（上） 提取-》切块-》保存为json或pickle----------------------------'''
#读取txt文件：with open（） as f
#读取pdf文件：with open（） as pdf 一页一页读
# #文件读取前50个字符
# def fileopen(file_path:str)->str:
#     with open(file_path,'r',encoding='utf-8') as f:
#         return f.read()
# print(fileopen("D:\Test.txt")[:50])'''打印前50个字符'''

#读取pdf文件
#地址："C:\Users\ikun\Desktop\陈俊亚 -本科 -实施工程师.pdf"
import pdfplumber
def rede_pdf_plumber(pdf_file)->str:
    text = " "
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text= page.extract_text()
            if page_text:
                text += page_text
                return text
#print(rede_pdf_plumber(r"C:\Users\ikun\Desktop\陈俊亚 -本科 -实施工程师.pdf"))
text = rede_pdf_plumber(r"C:\Users\ikun\Desktop\陈俊亚 -本科 -实施工程师.pdf")
'''---------------------day 3 文件操作（下）----------'''
#文本切分
def split_text(text:str,chunk_size:int = 500)->list:
    """将文本按照chunksize切分为list"""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks
chunks = split_text(text,200)
print(len(chunks))
print(chunks[0])
import json
def save_to_json(data,path:str):
    with open(path,'w',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=4)
save_to_json(chunks,r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json")

#生成向量








