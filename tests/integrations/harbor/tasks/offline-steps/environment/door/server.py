import socket
from http.server import BaseHTTPRequestHandler, HTTPServer


class Door(BaseHTTPRequestHandler):
    def do_GET(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP) as probe:
            probe.settimeout(0.1)
            try:
                probe.sendto(bytes([8, 0, 0, 0, 0, 0, 0, 1]), (self.path[1:], 0))
                probe.recv(64)
                answer = b"open"
            except OSError:
                answer = b"closed"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(answer)


HTTPServer(("", 9000), Door).serve_forever()
