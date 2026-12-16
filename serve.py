#!/usr/bin/env python3
"""Static server for the koi tank.

Same as `python3 -m http.server`, plus `Cache-Control: no-cache` on every response, so a
browser revalidates ES modules instead of running a stale copy after the source changed.

Usage:
  serve.py [PORT] [DIRECTORY] [--tls CERT KEY] [--redirect-to-https PORT]

--tls serves HTTPS instead of HTTP. WebGPU only runs in a secure context, so the LAN
address has to be HTTPS for the ray tracer to work on a phone; localhost is secure
enough on its own.
--redirect-to-https answers every request with a 302 to the same host on the HTTPS port.
"""
import functools
import http.server
import ssl
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        '.glb': 'model/gltf-binary',
        '.mjs': 'text/javascript',
    }

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def _redirect(self):
        port = getattr(self.server, 'redirect_port', 0)
        if not port:
            return False
        host = (self.headers.get('Host') or '').split(':')[0]
        self.send_response(302)
        self.send_header('Location', 'https://%s:%d%s' % (host, port, self.path))
        self.end_headers()
        return True

    def do_GET(self):
        if self._redirect():
            return
        super().do_GET()

    def do_HEAD(self):
        if self._redirect():
            return
        super().do_HEAD()


if __name__ == '__main__':
    argv = sys.argv[1:]
    port = 8898
    host = "0.0.0.0"
    directory = '~/ai/aquarium'
    tls = None
    redirect_port = 0
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--tls':
            tls = (argv[i + 1], argv[i + 2])
            i += 3
        elif a == '--host':
            host = argv[i + 1]
            i += 2
        elif a == '--redirect-to-https':
            redirect_port = int(argv[i + 1])
            i += 2
        elif port == 8898 and a.isdigit():
            port = int(a)
            i += 1
        else:
            directory = a
            i += 1

    handler = functools.partial(Handler, directory=directory)
    httpd = http.server.ThreadingHTTPServer((host, port), handler)
    httpd.redirect_port = redirect_port
    if tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=tls[0], keyfile=tls[1])
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        print('serving https on %d (cert %s)' % (port, tls[0]), flush=True)
    else:
        print('serving http on %d' % port, flush=True)
    if redirect_port:
        print('redirecting to https port %d' % redirect_port, flush=True)
    httpd.serve_forever()
