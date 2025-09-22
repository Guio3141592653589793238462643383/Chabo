from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Literal
from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client_openai = OpenAI(api_key=api_key)

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

class MensajeIndividual(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class Mensaje(BaseModel):
    mensajes: List[MensajeIndividual]

@app.post("/chat")
async def chat(request: Mensaje):
    try:
        respuesta = client_openai.chat.completions.create(
            model="gpt-4",
            messages=[{
                "role": "system",
                "content": (
                    "You are an assistant that builds a professional profile."
                    "Keep all the information within the conversation."
                    "When the user provides data, add it to the profile and confirm briefly."
                    "When the user asks to generate the profile, create a professional summary and suggest suitable roles."
                )
            }] + [m.dict() for m in request.mensajes]
        )
        reply = respuesta.choices[0].message.content.strip()
        return JSONResponse(content={"reply": reply})
    except Exception as e:
        return JSONResponse(content={"reply": f"Error: {str(e)}"})

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("asistente.html", {"request": request})
