import http.server
import socket
import socketserver
import sys
import webbrowser
from pathlib import Path

PUERTO = 8080
DIRECTORIO_PWA = Path(__file__).resolve().parent / "app_movil_pwa"


class PWAHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".webmanifest": "application/manifest+json",
        ".js": "application/javascript",
        ".json": "application/json",
        ".bin": "application/octet-stream",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORIO_PWA), **kwargs)

    def end_headers(self):
        # Evitar caché agresiva durante pruebas locales manteniendo soporte SW
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def obtener_ip_local():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    if not DIRECTORIO_PWA.exists():
        raise FileNotFoundError(f"No se encontró la carpeta de la app móvil: {DIRECTORIO_PWA}")

    ip_local = obtener_ip_local()
    print("=" * 65)
    print("  APP MÓVIL OFFLINE (PWA) - DIAGNÓSTICO DE LECHUGAS")
    print("=" * 65)
    print(f"  En este computador: http://localhost:{PUERTO}")
    print(f"  En tu red Wi-Fi:    http://{ip_local}:{PUERTO}")
    print("  Nota: Para instalarla como App Offline en Android/iPhone")
    print("        súbela gratis con HTTPS (Netlify Drop / GitHub Pages).")
    print("  Presiona Ctrl+C para detener el servidor.")
    print("=" * 65)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("0.0.0.0", PUERTO), PWAHandler) as httpd:
        if "--no-browser" not in sys.argv:
            try:
                webbrowser.open(f"http://localhost:{PUERTO}")
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServidor detenido.")
