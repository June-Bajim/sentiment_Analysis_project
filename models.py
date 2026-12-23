from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    gender = db.Column(db.String(10), nullable=False, default="unknown")
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)


class Run(db.Model):
    __tablename__ = "analysis_run"
    id = db.Column(db.Integer, primary_key=True)
    owner = db.Column(db.Integer, db.ForeignKey("user.id"), index=True, nullable=False)
    created = db.Column(db.DateTime, server_default=db.func.now())
    counts = db.Column(db.JSON, nullable=False)


class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), nullable=False)
    body = db.Column(db.Text, nullable=False)
    created = db.Column(db.DateTime, server_default=db.func.now())


class Admin(db.Model):
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), primary_key=True)


class Dataset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    owner = db.Column(db.Integer, db.ForeignKey("user.id"), index=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    created = db.Column(db.DateTime, server_default=db.func.now())
    size = db.Column(db.Integer, nullable=False)
    rows = db.Column(db.JSON, nullable=False)
