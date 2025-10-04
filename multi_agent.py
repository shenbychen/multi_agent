from zhipuai import ZhipuAI
import time
import json #把文本块转化成json格式
import numpy as np #NumPy 负责向量的数学表示和操作。
import logging
import faiss #索引
import pdfplumber #提取pdf格式的文件
import pickle#将文本块保存为pickle格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
class agent_A:
    #类属性：api key,two models,history_list,chunks_list,embeddings,index
    def __init__(self,api_key: str, model_chat: "glm-4", model_embedding: "embedding-3"):
        self.api_key = api_key
        self.model_chat = model_chat
        self.model_embedding = model_embedding
        self.conversation_history = []
        self.chunks = []
        self.embeddings = []
        self.index = None
        self.client = ZhipuAI(api_key=api_key)
    #方法
    #方法1：读取txt数据
    def read_txt(self,path:str)->str:
        with open(path,'r',encoding='utf-8') as f:
            return f.read()
    #方法2：读取pdf文件
    def read_pdf(self,path:str)->str:
        text = ""
        #pdf文件读取步骤：创空字符用来一页页读取-》用pdfplumber打开-》一页页读取
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
                    text += "\n"
        return text
    #方法3：文本分块：为向量化做准备
    def split_text(self,text:str,chunk_size = 500)->list:
        self.chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        logging.info(f":文本被分成{len(self.chunks)}块")
        return self.chunks
    #方法4：保存为json格式：
    def save_chunks(self,path:str)->None:
        with open(path,'w',encoding='utf-8') as f:
            json.dump(self.chunks,f,ensure_ascii=False,indent=4)
            logging.info("已将文本块保存为json格式")

    #方法5：读取文本块
    def load_chunks(self,path:str)->list:
        with open(path,'r',encoding='utf-8') as f:
            self.chunks = json.load(f)
        logging.info(f"成功读取{len(self.chunks)}个文本块")
        return self.chunks
    #方法6：生成向量：
    def generate_embeddings(self):
        if not self.chunks:
            logging.info("没有可生成向量的文本块")

        for i,text in enumerate(self.chunks):#对每个文本块遍历
            for attempt in range(3):#每个文本块都可重试三次
                try:
                    response = self.client.embeddings.create(model = self.model_embedding, input = text)
                    emb = np.array(response.data[0].embedding)
                    self.embeddings.append(emb)#至此向量化成功
                    logging.info(f"第{i}个文本块调用成功，这是这个文本块第{attempt}次调用")
                    break
                except Exception as e:
                    logging.warning(f"第{i}个文本块调用失败，这个文本块第{attempt}次调用失败:{e}")
                    time.sleep(1)
            else:
                logging.info(f"第{i}个文本块调用失败，跳过该块")
        if not self.embeddings:
            logging.warning("文本块向量化失败")
        self.embeddings = np.array(self.embeddings).astype("float32")
        logging.info(f"生成 {len(self.embeddings)} 个向量")
        return self.embeddings
    #方法7：保存向量
    def save_embeddings(self,path:str)->None:
        with open(path,'wb') as f:
            pickle.dump(self.embeddings,f,)

    #方法8：加载向量：
    def load_embeddings(self,path:str)->None:
        with open(path,'rb') as f:
            self.embeddings = pickle.load(f)
    #方法9：建立索引,将向量存入索引库
    def build_faiss_index(self):
        if self.embeddings is None or self.embeddings.size == 0:
            logging.error("没有向量，无法建立 FAISS 索引")
            return
        dim = self.embeddings.shape[1] #获取向量维度
        self.index = faiss.IndexFlatL2(dim)
        self.embeddings = self.embeddings.astype("float32")
        self.index.add(self.embeddings)
        return self.index
    #方法10：检索 ，至此数据已经完成切片-》json化-》向量化-》向量存入索引库
    #通过将输入向量化，numpy化，然后在索引库中找相似索引
    def retrieve(self,qurey,top_k=3):
        for attempt in range(3):
            try:
                response = self.client.embeddings.create(model = self.model_embedding, input = qurey)
                qu = np.array(response.data[0].embedding).astype("float32").reshape(1, -1)
                distances,indices = self.index.search(qu, top_k)#查找k个和qu相似的索引
                results = [self.chunks[i] for i in indices[0]]#遍历indices[0]中的每个值，取出对应文本块
                return results
            except Exception as e:
                logging.warning(e,f"第{attempt}次检索失败")
        return []
class agent_B:
    def __init__(self,api_key: str, model_chat: "glm-4"):
        self.api_key = api_key
        self.model_chat = model_chat
        self.conversation_history = []
        self.client = ZhipuAI(api_key=api_key)
    def answer(self,qurey):
        self.conversation_history.append({"role":"user" , "content" : qurey })
        response = self.client.chat.completions.create(
            model=self.model_chat,
            messages=self.conversation_history)
        answer = response.choices[0].message.content
        self.conversation_history.append({"role":"assistant" , "content" : answer})
        return answer
if __name__ == '__main__':
    API_KEY = "730785cc4317479184470bdcd48d4f6e.MGOqmtyii4xeCJQn"
    #agent_A 读取数据，检索数据
    agent_a = agent_A(api_key=API_KEY, model_chat="glm-4", model_embedding="embedding-3")
    #agent_a 读取数据
    text = agent_a.read_pdf(r"D:\PythonProject\Py_8.7\ZhipuAI\陈俊亚 -本科 -实施工程师.pdf")
    #a 切分数据
    chunks = []
    chunks = agent_a.split_text(text)
    #保存为json格式
    agent_a.save_chunks(r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json")
    chunks = agent_a.load_chunks(r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json")
    embeddings = agent_a.generate_embeddings()
    #a 建立索引
    agent_a.build_faiss_index()
    #a 检索数据
    qurey = input("请输入问题：")
    pro = agent_a.retrieve(qurey)
    print("检索出的数据：",pro)
    #建立agent_b用来生成答案
    agent_b = agent_B(api_key=API_KEY, model_chat="glm-4")
    pro_text = "\n".join(pro)  # 将检索结果列表合并成文本
    pro_text = pro_text.encode('utf-8').decode('utf-8')
    qurey = qurey.encode('utf-8').decode('utf-8')
    answer = agent_b.answer(f"请根据以下内容回答问题：{pro_text}，问题：{qurey}")
    print(answer)