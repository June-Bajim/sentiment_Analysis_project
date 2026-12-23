
import numpy as np
import pytest
from app1 import create_app, database_uri
from analysis_service import evaluate
from benchmarks import load_benchmarks
from portable import export, load
from sklearn.metrics import classification_report


def test_railway_configuration(monkeypatch):
    assert database_uri("postgres://u:p%40ss@db:5432/name") == "postgresql+psycopg://u:p%40ss@db:5432/name"
    assert database_uri("postgresql://host/db") == "postgresql+psycopg://host/db"
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID","test")
    monkeypatch.delenv("SECRET_KEY",raising=False)
    with pytest.raises(RuntimeError):
        create_app()
    monkeypatch.setenv("SECRET_KEY","a"*40)
    monkeypatch.setenv("DATABASE_URL","sqlite:///test")
    with pytest.raises(RuntimeError):
        create_app()


def test_health():
    app = create_app(dict(TESTING=True,SQLALCHEMY_DATABASE_URI="sqlite://"))
    assert app.test_client().get("/health").json == {"status":"ok"}


def test_portable_parity(tmp_path):
    import joblib
    from benchmarks import ROOT
    from contextual import features
    from threadpoolctl import threadpool_limits
    reference = joblib.load(ROOT / "calibrated.joblib")
    artifact = tmp_path / "model.safetensors"
    export(reference, artifact)
    portable = load(artifact)
    data,_ = load_benchmarks()
    rows = [r["content"] for batch in data.values() for r in batch]
    rows.extend(["", "a", "Nice NICE nice app", "ça va?", "🎁", "testing "*400])
    with threadpool_limits(limits=1):
        x = features(reference,rows)[0]
        y = features(portable,rows)[0]
    assert np.allclose(x,y,atol=1e-5)
    assert np.allclose(reference["head"].decision_function(x),
                       portable["head"].decision_function(y),atol=1e-5)


def test_report_equivalence():
    expected = ["positive","negative","mixed","neutral","neutral"]
    predicted = ["negative","negative","positive","neutral","mixed"]
    report = evaluate([dict(expected=a,sentiment=b) for a,b in zip(expected,predicted)])["report"]
    assert report==classification_report(expected,predicted,output_dict=True,zero_division=0)
