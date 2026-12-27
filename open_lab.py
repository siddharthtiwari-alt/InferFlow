"""Start a local lab if needed. Open a browser only after readiness."""
import json
import webbrowser
from urllib.request import build_opener, ProxyHandler
import uvicorn


def open_lab():
    port = 8100
    url = f'http://127.0.0.1:{port}/'
    try:
        http = build_opener(ProxyHandler({}))
        with http.open(url+'openapi.json',timeout=2) as response:
            name = json.load(response)['info']['title']
        if name != 'InferFlow Studio':
            raise SystemExit('Port occupied by another application.')
        webbrowser.open(url)
        return
    except OSError:
        pass

    class BrowserServer(uvicorn.Server):
        async def startup(self,sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                webbrowser.open(url)

    from studio import app
    BrowserServer(uvicorn.Config(app,host='127.0.0.1',port=port,access_log=False)).run()


if __name__=='__main__':
    open_lab()
