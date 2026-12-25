"""Run on loopback with python -m uvicorn src.api:app."""
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field
from src.local_model import LocalModel, ROOT


class Draft(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str=Field(min_length=1,max_length=2000)
    model:Literal['Balanced','Replay']='Balanced'


def create_app(factory=LocalModel):
    lock=Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.editor=factory()
        yield

    api=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    api.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])

    @api.middleware('http')
    async def headers(request:Request,call_next):
        if request.method=='POST':
            if request.headers.get('origin',str(request.base_url).rstrip('/'))!=str(request.base_url).rstrip('/'):
                return JSONResponse({'detail':'Use this local editor.'},403)
            if request.headers.get('content-type','').split(';')[0]!='application/json':
                return JSONResponse({'detail':'JSON required.'},415)
            size=request.headers.get('content-length','')
            if not size.isdigit() or len(size)>6 or int(size)>16000:
                return JSONResponse({'detail':'Request too large.'},413)
        response=await call_next(request)
        response.headers['Cache-Control']='no-store'
        response.headers['Content-Security-Policy']="default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        return response

    @api.get('/health')
    def health():
        editor=api.state.editor
        return dict(models=editor.names,device=editor.device)

    @api.post('/v1/revisions')
    def revise(draft:Draft):
        editor=api.state.editor
        if draft.model not in editor.names:
            raise HTTPException(422,'Model unavailable.')
        if not draft.text.strip():
            raise HTTPException(422,'Enter an English draft.')
        if not lock.acquire(blocking=False):
            raise HTTPException(429,'Another draft is being revised. Try again shortly.')
        try:
            parts=editor.revise(draft.text,draft.model)
            return dict(model=draft.model,parts=parts,revision=''.join(p['revision'] for p in parts))
        except ValueError as err:
            raise HTTPException(422,str(err)) from err
        except Exception as err:
            raise HTTPException(503,'The local model could not finish this revision.') from err
        finally:
            lock.release()

    api.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='editor')
    return api


app=create_app()
