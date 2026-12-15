"""Optional loopback-only viewer for browsers with file:// restrictions."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import argparse
import re
import urllib.parse
import webbrowser

ROOT = Path(__file__).resolve().parent

class Viewer(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kw):
        super().__init__(*args, directory=str(ROOT), **kw)

    def list_directory(self, path):
        self.send_error(404)
        return None

    def log_message(self, *args):
        pass

    def do_GET(self):
        name = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if not name.endswith(('.mp4','.wav')):
            return super().do_GET()
        if not re.fullmatch(r"/(?:media/(A|B|C1|C2)/E[0-9]{2}_(A|B|C1|C2)\.mp4|studio-data/audio/E(?:01|08|10)\.wav)",name):
            return self.send_error(404)
        file = ROOT / name[1:]
        if not file.is_file() or ROOT not in file.resolve().parents:
            return self.send_error(404)
        length = file.stat().st_size
        start,end=0,length-1
        req=re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range',''))
        if req and any(req.groups()):
            a,b=req.groups()
            start=int(a) if a else max(0,length-int(b))
            if a and b:
                end=min(end,int(b))
            if start>end:
                self.send_response(416)
                self.send_header('Content-Range',f'bytes */{length}')
                self.end_headers()
                return
            self.send_response(206)
            self.send_header('Content-Range',f'bytes {start}-{end}/{length}')
        else:
            self.send_response(200)
        self.send_header('Content-Type','video/mp4' if name.endswith('.mp4') else 'audio/wav')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(end-start+1))
        self.end_headers()
        try:
            with file.open('rb') as f:
                f.seek(start)
                while start<=end:
                    block=f.read(min(end-start+1,65536))
                    if not block:
                        break
                    self.wfile.write(block)
                    start+=len(block)
        except (BrokenPipeError,ConnectionResetError):
            pass

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8797)
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Viewer) as http:
        url=f'http://127.0.0.1:{http.server_port}/'
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
