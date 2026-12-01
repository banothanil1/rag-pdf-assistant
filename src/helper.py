import os
import time
from dotenv import load_dotenv
from langchain_classic.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_classic.docstore.document import Document
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_classic.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from src.prompts import prompt,refine_prompt
load_dotenv()
os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY")

def file_processing(filePath:str):
    """this function processes the filePath given pdf and returns the chunks"""
    try:
        loader = PyPDFLoader(file_path=filePath)
        data = loader.load()
        
        all_data = " "
        for doc in data:
            all_data += doc.page_content
        splitter = TokenTextSplitter(chunk_size=10000, chunk_overlap=200)
        chunks = splitter.split_text(all_data)
        
        document_ques_gen = [Document(page_content=t) for t in chunks]

        splitter = TokenTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(document_ques_gen)
        chunks

        return document_ques_gen, chunks

    except Exception as e:
        print(f"Exception occured ie: {e}" )

def llm_pipeline(filePath:str):
    """this function takes the filePath and returns the questions and answers"""
    try:
        document_ques_gen, chunks = file_processing(filePath=filePath)
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.5)

        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

        ques_gen_chain = load_summarize_chain(llm=llm,chain_type="refine",verbose=True,question_prompt=prompt,refine_prompt=refine_prompt)

        questions = ques_gen_chain.run(chunks)

        batch_size = 20
        vector_store = None

        for i in range(0, len(document_ques_gen), batch_size):
            batch = document_ques_gen[i:i + batch_size]

            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)

            print(f"Embedded {min(i + batch_size, len(document_ques_gen))} / {len(document_ques_gen)}")
            time.sleep(65)

        retriever = vector_store.as_retriever(search_kwargs={"k": 4})

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )

        return qa_chain, questions

    except Exception as e:
        print(f"Exception Occured ie: {e}")

