import os
import secrets
import json
from pathlib import Path
from time import monotonic
from collections import Counter
from functools import wraps

from email_validator import validate_email
from flask import Flask, request, session, render_template, redirect, flash, jsonify, g
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from werkzeug.security import generate_password_hash, check_password_hash

from insights import recommend
from models import db, User, Run, Message
from analysis_service import analyze, parse_reviews, evaluate


def database_uri(value):
    for scheme in ("postgres://", "postgresql://"):
        if value.startswith(scheme):
            return "postgresql+psycopg://" + value[len(scheme):]
    return value


def create_app(config=None):
    app = Flask(__name__)
    hosted = bool(os.getenv("RAILWAY_ENVIRONMENT_ID"))
    url = database_uri(os.getenv("DATABASE_URL") or "sqlite:///senti.db")
    if hosted and (not url.startswith("postgresql+psycopg://") or len(os.getenv("SECRET_KEY","")) < 32):
        raise RuntimeError("Set a PostgreSQL DATABASE_URL and a strong SECRET_KEY on Railway")
    if url.startswith("postgresql+psycopg://"):
        from sqlalchemy.pool import NullPool
        app.config["SQLALCHEMY_ENGINE_OPTIONS"] = dict(
            poolclass=NullPool, connect_args={"connect_timeout":10},hide_parameters=True)

    app.config.update(
        SECRET_KEY=os.getenv("SECRET_KEY") or secrets.token_hex(32),
        SQLALCHEMY_DATABASE_URI=url,
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=hosted or os.getenv("HTTPS_ONLY") == "1",
        MAX_CONTENT_LENGTH=12_000_000,
        RATELIMIT_STORAGE_URI=os.getenv("LIMITER_URL", "memory://"),
    )
    app.config.update(config or {})
    db.init_app(app)
    CSRFProtect(app)
    def client_address():
        return (request.headers.get("X-Real-IP") if hosted else None) or get_remote_address()
    app.extensions["senti_limiter"] = limiter = Limiter(client_address, app=app)
    with app.app_context():
        db.create_all()

    @app.get("/health")
    def health():
        db.session.execute(db.text("SELECT 1"))
        return jsonify(status="ok")

    @app.before_request
    def current_user():
        g.started = monotonic()
        g.user = db.session.get(User, session["user_id"]) if "user_id" in session else None

    @app.after_request
    def headers(response):
        if hosted and request.endpoint not in ("static","health"):
            app.logger.info("method=%s endpoint=%s status=%d ms=%d", request.method,
                            request.endpoint, response.status_code,
                            (monotonic()-getattr(g,"started",monotonic()))*1000)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(SQLAlchemyError)
    def database_error(error):
        db.session.rollback()
        app.logger.error("Database failure %s", type(error).__name__)
        return "Database unavailable. Please retry later.", 503

    def private(view):
        @wraps(view)
        def checked(*args, **kwargs):
            if not g.user:
                if request.method == "POST":
                    return jsonify(error="Sign in again."), 401
                return redirect("/login")
            return view(*args, **kwargs)
        return checked

    @app.get("/")
    @app.get("/index")
    def index():
        return redirect("/predictions" if g.user else "/login")

    @app.route("/login", methods=["GET", "POST"])
    @app.route("/signup", methods=["GET", "POST"])
    @app.route("/contact", methods=["GET", "POST"])
    @limiter.limit("10 per minute", methods=["POST"])
    def form():
        page = request.path[1:]
        if request.method == "GET":
            return render_template(page + ".html")
        data = request.form
        password = data.get("password", "")
        name = data.get("name", "").strip()
        try:
            email = validate_email(data.get("email", ""), check_deliverability=False).normalized.lower()
            if len(email) > 100:
                raise ValueError()
        except ValueError:
            flash("Enter a valid email address up to 100 characters.")
            return redirect(request.path)
        if page == "contact":
            body = data.get("message", "").strip()
            if 1 <= len(body) <= 3000:
                db.session.add(Message(email=email, body=body))
                db.session.commit()
                flash("Message saved for the site team.")
            else:
                flash("Enter a message up to 3,000 characters.")
        elif page == "signup":
            if not 1 <= len(name) <= 100 or not 12 <= len(password) <= 128:
                flash("Enter your name and a 12–128 character password.")
            else:
                db.session.add(User(email=email, name=name, password=generate_password_hash(password)))
                try:
                    db.session.commit()
                except IntegrityError:
                    db.session.rollback()
                    flash("Account could not be created. Check your email or sign in.")
                else:
                    flash("Account created. Sign in to continue.")
                    return redirect("/login")
        else:
            user = User.query.filter(db.func.lower(User.email) == email).first()
            if user and 0 < len(password) <= 128 and check_password_hash(user.password, password):
                session.clear()
                session["user_id"] = user.id
                return redirect("/predictions")
            flash("Invalid email or password.")
        return redirect(request.path)

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect("/login")

    @app.route("/predictions", methods=["GET", "POST"])
    @private
    @limiter.limit("20 per minute", methods=["POST"])
    def predict():
        if request.method == "GET":
            return render_template("predictions.html")
        try:
            rows, labels = parse_reviews(request)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        try:
            results = analyze(rows)
        except FileNotFoundError:
            return jsonify(error="Model unavailable. See the README training instructions."), 503
        for r, label in zip(results, labels):
            r["expected"] = label
        counts = Counter(r["sentiment"] for r in results)
        db.session.add(Run(owner=g.user.id, counts=dict(counts)))
        db.session.commit()
        return jsonify(results=results, counts=counts, recommendations=recommend(results), evaluation=evaluate(results))

    @app.get("/history")
    @private
    def history():
        runs = Run.query.filter_by(owner=g.user.id).order_by(Run.id.desc()).limit(50).all()
        return render_template("history.html", runs=runs)

    @app.get("/about")
    @private
    def about():
        try:
            metrics = json.loads(Path(__file__).with_name("metrics.json").read_text())
        except FileNotFoundError:
            metrics = None
        from analysis_service import calibrated_model
        try:
            scores = calibrated_model()["metrics"]
        except FileNotFoundError:
            scores = None
        return render_template("about.html", m=metrics, encoder=scores)

    from workspace import setup_workspace
    setup_workspace(app, private, limiter)
    return app


if __name__ == "__main__":
    create_app().run()
