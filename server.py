"""Railway production entry point. No credentials or review bodies in logs."""
import logging
import os
import time

from waitress import serve
from sqlalchemy.exc import OperationalError
from app1 import create_app
from analysis_service import analyze


def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s %(message)s")
    port = int(os.environ.get("PORT","8080"))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid PORT")
    for attempt in range(6):
        try:
            app = create_app()
            break
        except OperationalError:
            logging.warning("Database unavailable at startup, attempt %d",attempt+1)
            if attempt == 5:
                raise SystemExit("Database startup timed out")
            time.sleep(min(2**attempt,10))
    analyze(["Startup check"])
    logging.info("Model ready. Listening on port %d",port)
    serve(app, host="0.0.0.0",port=port,threads=2,connection_limit=40,
          max_request_body_size=app.config["MAX_CONTENT_LENGTH"],
          url_scheme="https" if app.config["SESSION_COOKIE_SECURE"] else "http")


if __name__=="__main__":
    main()
