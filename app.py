from fastapi import FastAPI, Form, Request, Response, File, Depends, HTTPException, status
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.encoders import jsonable_encoder
from src.helper import file_processing,llm_pipeline
import uvicorn
import os
import aiofiles
import json
import csv

app = FastAPI()
app.mount("/static",StaticFiles(directory="static"),name="static")

templates = Jinja2Templates(directory="templates")

@app.get("/")
async def index(request: Request):
    """this function is for the index page"""
    return templates.TemplateResponse("index.html",{"request": request})

@app.get("/upload")
async def chat(request: Request, pdf_file:bytes = File(), filename: str = Form(...)):
    """this function is for the file uploading"""
    try:
        base_folder = 'static/docs'
        if not os.path.isdir(base_folder):
            os.mkdir(base_folder)
        pdf_filename = os.path.join(base_folder,filename)
        async with aiofiles.open(pdf_filename,'wb') as f:
            await f.write(pdf_file)
    
        response_data = jsonable_encoder(json.dumps({"msg": 'success', "pdf_filename": pdf_filename}))
        res = Response(response_data)
        return res
    except Exception as e:
        print(f"Exception occured ie:{e}")

def get_csv(file_path:str):
    """this function question llm model and stores the answer along with question in csv"""
    try:
        answer_generating_chain, questions = llm_pipeline(filePath=file_path)
        base_folder = 'static/output'
        if not os.path.isdir(base_folder):
            os.mkdir(base_folder)
        output_file = base_folder + "QA.csv"
        with open (output_file,'w', newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["Question","Answer"])

            for question in questions:
                print("Question: ", question)
                answer = answer_generating_chain.run(question)
                print("Answer: ", answer)

                #saving answer to csv
                csv_writer.writerow([question,answer])

        return output_file
            
    except Exception as e:
        print(f"Exception occured ie: {e}")

@app.post("/analyze")
async def chat(request: Request, pdf_filename:str = Form(...)):
    output_file = get_csv(pdf_filename)
    response_data = jsonable_encoder(json.dumps({"output_file":output_file}))
    res = Response(response_data)
    return res