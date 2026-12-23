"""Isolated web server for the optional browser test."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app1 import create_app
from waitress import serve

if __name__ == "__main__":
    serve(create_app(dict(SQLALCHEMY_DATABASE_URI="sqlite://")), host="127.0.0.1", port=8081)
