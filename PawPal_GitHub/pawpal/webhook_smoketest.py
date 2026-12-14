"""Self-contained local HTTP integration test, independent of n8n Cloud.

Run python -m pawpal.webhook_smoketest. It creates an ephemeral local server,
POSTs a real care summary and asserts the server received expected data.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from .mdp import build_mdp,policy_iteration
from .assistant import structured_recommendation,explanation,send_webhook


def main():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length=int(self.headers.get('Content-Length','0'))
            payload=json.loads(self.rfile.read(length))
            approved=(self.path=='/pawpal-care-summary' and
                payload.get('project')=='PawPal' and
                payload.get('action') in ('Feed','Walk','Rest','Restock') and
                len(payload.get('simulated_state',[]))==4)
            out=json.dumps({'accepted':approved,'action':payload.get('action'),
                            'source':'local test receiver (not n8n)'}).encode()
            self.send_response(200 if approved else 400)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(out)))
            self.end_headers();self.wfile.write(out)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    worker=Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        P,R=build_mdp();policy,_,_=policy_iteration(P,R)
        ctx=structured_recommendation(9,False,False,True,policy)
        msg,_=explanation(ctx)
        response=send_webhook(ctx,msg,f'http://127.0.0.1:{server.server_port}/pawpal-care-summary')
        body=json.loads(response['body'])
        assert response['http_status']==200 and body['accepted']
        print('LOCAL WEBHOOK SMOKE TEST PASSED')
        print(json.dumps(body,indent=2))
        print('Note: this validates Python -> local HTTP; it does NOT verify n8n Cloud.')
    finally:
        server.shutdown();server.server_close()

if __name__=='__main__':main()
