"""Start the local viewer and open the browser."""

import argparse
import json
import os
import signal
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(prog="mdfoam_droplet_viewer")
    ap.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765, only on 127.0.0.1)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    ap.add_argument("--demo", action="store_true", help="open an isolated session with two analyzed synthetic cases")
    args = ap.parse_args()

    if not args.demo:
        _serve(args)
        return

    # Uvicorn re-raises shutdown signals after the server has stopped. Make
    # them unwind the temporary session instead of terminating the process.
    signals = [signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):
        signals.append(signal.SIGBREAK)
    previous = {sig: signal.signal(sig, signal.default_int_handler) for sig in signals}
    try:
        _serve_demo(args, ap)
    except KeyboardInterrupt:
        pass
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _serve_demo(args, parser: argparse.ArgumentParser) -> None:
    with TemporaryDirectory(prefix="mdfoam-droplet-demo-") as directory:
        root = Path(directory)
        os.environ["MDFOAM_DROPLET_CACHE"] = str(root / "cache")
        from . import server
        from .demo import generate

        print("Preparing two synthetic droplets...", flush=True)
        cases = root / "cases"
        generate(cases)
        settings = json.loads((cases / "settings.json").read_text(encoding="utf-8"))
        analyzer = server.S.analyzer
        analyzer.workers = 2
        server.scan(server.ScanReq(path=str(cases)))
        server.analyze(server.AnalyzeReq(settings=settings))
        try:
            analyzer.wait()
            results = analyzer.results.values()
            if analyzer.job.state != "done" or len(results) != 2 or not all(
                result["status"] == "done" and any(row["status"] == "ok" for row in result["rows"])
                for result in results
            ):
                parser.exit(1, "Could not analyze the synthetic cases.\n")
            _serve(args)
        finally:
            analyzer.stop()
            analyzer.wait()


def _serve(args) -> None:
    import uvicorn

    url = f"http://127.0.0.1:{args.port}/"
    browser = threading.Timer(1.2, webbrowser.open, args=(url,))
    if not args.no_browser:
        browser.start()
    print(f"mdFOAM Droplet Viewer: {url}  (Ctrl+C to quit)")
    try:
        uvicorn.run("mdfoam_droplet_viewer.server:app", host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        browser.cancel()


if __name__ == "__main__":
    main()
