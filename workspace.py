import click
from collections import Counter
from flask import request, g, abort, render_template, redirect, jsonify
from sqlalchemy.orm import defer

from insights import recommend
from models import db, Admin, Dataset, User, Run, Message
from analysis_service import analyze, evaluate, LABELS


def validated_rows(data):
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not 1 <= len(rows) <= 500:
        abort(400)
    for pair in rows:
        if (not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
                or not pair[0].strip() or len(pair[0]) > 5000 or pair[1] not in LABELS + [""]):
            abort(400)
    return rows


def run_rows(rows):
    results = analyze([pair[0] for pair in rows])
    for r, pair in zip(results, rows):
        r["expected"] = pair[1]
    return dict(results=results, counts=Counter(r["sentiment"] for r in results),
                recommendations=recommend(results), evaluation=evaluate(results))


def setup_workspace(app, private, limiter):
    @app.before_request
    def admin_status():
        g.admin = bool(g.user and db.session.get(Admin, g.user.id))

    @app.cli.command("grant-admin")
    @click.argument("email")
    def grant(email):
        user = User.query.filter_by(email=email.lower()).first_or_404()
        db.session.merge(Admin(user_id=user.id))
        db.session.commit()
        click.echo("Granted administrator access.")

    @app.post("/report/<fmt>")
    @private
    @limiter.limit("6 per minute")
    def report(fmt):
        from reports import generate
        if fmt not in ("pdf","xlsx"):
            abort(404)
        return generate(run_rows(validated_rows(request.get_json())), fmt)

    @app.get("/admin")
    @private
    def admin():
        if not g.admin:
            abort(403)
        return render_template("datasets.html", admin=True, users=User.query.count(),
                               runs=Run.query.count(), messages=Message.query.order_by(Message.id.desc()).limit(50),
                               items=Dataset.query.options(defer(Dataset.rows)).order_by(Dataset.id.desc()).all())

    @app.route("/datasets", methods=["GET","POST"])
    @private
    @limiter.limit("10 per minute", methods=["POST"])
    def datasets():
        if request.method == "GET":
            items = Dataset.query.options(defer(Dataset.rows)).filter_by(owner=g.user.id)
            return render_template("datasets.html", items=items.order_by(Dataset.id.desc()).all())
        data = request.get_json()
        rows = validated_rows(data)
        name = data.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
            abort(400)
        db.session.add(Dataset(owner=g.user.id, name=name.strip(), size=len(rows), rows=rows))
        db.session.commit()
        return jsonify(saved=True), 201

    @app.post("/datasets/<int:key>/delete")
    @private
    def delete(key):
        item = db.get_or_404(Dataset,key)
        if not g.admin and item.owner != g.user.id:
            abort(404)
        db.session.delete(item)
        db.session.commit()
        return redirect("/datasets" if item.owner == g.user.id else "/admin")

    @app.post("/datasets/<int:key>/analyze")
    @private
    @limiter.limit("20 per minute")
    def replay(key):
        item = Dataset.query.filter_by(id=key, owner=g.user.id).first_or_404()
        return jsonify(run_rows(item.rows))
