"""Serve the map configurator and TUMFTM replay on the local machine."""

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import webbrowser

from live_2d_sim import DemoOval, MapTrack, prepare_line, replay_data, run_lap
from laptimesim.src.endurance import pack_sweep
from skidpad import skidpad_replay


WEB_DIR = Path(__file__).resolve().parent / "web"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


def requested_track(payload):
    if not isinstance(payload, dict):
        raise ValueError("Zahtjev za simulaciju mora biti JSON objekat.")
    if payload.get("example") is True:
        return DemoOval()
    if "samples" in payload:
        return MapTrack(payload["samples"])
    return MapTrack.from_map(payload.get("coordinates"))


def simulate_request(payload):
    if isinstance(payload, dict) and payload.get("skidpad") is True:
        return skidpad_replay(float(payload.get("mass", 300)))
    track = requested_track(payload)
    return replay_data(track, float(payload.get("mass", 300)), payload.get("model", "qss"),
                       float(payload.get("width", 3.0)), payload.get("optimize") is True)


def endurance_request(payload):
    if isinstance(payload, dict) and payload.get("skidpad") is True:
        raise ValueError("Za Endurance izaberi probnu, nacrtanu ili uvezenu stazu.")
    track, _, optimization = prepare_line(requested_track(payload), float(payload.get("width", 3.0)),
                                          payload.get("optimize") is True)
    result = pack_sweep(track, float(payload.get("dryMass", 265)), float(payload.get("distanceKm", 22)), run_lap)
    return dict(result, track=track.pars_track["trackname"], optimization=optimization)


class DemoHandler(BaseHTTPRequestHandler):
    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.respond(status, "application/json; charset=utf-8", body)

    def do_GET(self):
        if self.path not in ASSETS:
            self.send_error(404)
            return
        name, content_type = ASSETS[self.path]
        self.respond(200, content_type, (WEB_DIR / name).read_bytes())

    def do_POST(self):
        handlers = {"/simulate": simulate_request, "/endurance": endurance_request}
        if self.path not in handlers:
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Očekivan je JSON zahtjev."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 100_000:
                raise ValueError("Zahtjev je prazan ili prevelik.")
            data = handlers[self.path](json.loads(self.rfile.read(length)))
            self.send_json(200, data)
        except (ValueError, TypeError, OverflowError) as error:
            self.send_json(400, {"error": str(error)})
            return
        except RuntimeError as error:
            logging.warning("Could not solve the selected track: %s", error)
            self.send_json(422, {"error": "Solver nije našao profil brzine. Probaj blaži prelaz između krivina."})
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--open", action="store_true", help="Open the configurator in the default browser.")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"FS Electric · {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
