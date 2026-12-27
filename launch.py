"""Reuse an existing InferFlow instance, or open the UI once Uvicorn is ready."""
import json
from urllib.request import build_opener, ProxyHandler
import webbrowser
import uvicorn
from queue_server import app

URL = 'http://127.0.0.1:8092/'


def running():
    try:
        with build_opener(ProxyHandler({})).open(URL+'openapi.json',timeout=2) as r:
            return json.load(r)['info']['title']=='InferFlow'
    except (OSError, KeyError, ValueError, TypeError):
        return False


class LocalServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            webbrowser.open(URL)


if __name__=='__main__':
    if running():
        webbrowser.open(URL)
    else:
        LocalServer(uvicorn.Config(app,host='127.0.0.1',port=8092,access_log=False)).run()
