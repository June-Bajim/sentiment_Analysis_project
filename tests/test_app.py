import io
import re

import numpy as np
import pytest

from app1 import create_app
from models import Message, Run
from analysis_service import load_model


class FixtureModel:
    classes_ = np.array(["negative", "neutral", "positive"])

    def predict_proba(self, rows):
        return np.array([[.45, .35, .20] if "bad" in s else [.1, .8, .1]
                         if "ok" in s else [.1, .2, .7] for s in rows])


@pytest.fixture
def app(monkeypatch):
    # Exercise the reproducible legacy baseline with the original three-class stub.
    from analysis_service import legacy_analyze
    monkeypatch.setattr("app1.analyze",legacy_analyze)
    monkeypatch.setattr("workspace.analyze",legacy_analyze)
    monkeypatch.setattr("analysis_service.load_model", lambda: (FixtureModel(), {}))
    return create_app(dict(TESTING=True, SQLALCHEMY_DATABASE_URI="sqlite://",
                           RATELIMIT_ENABLED=False))


def token(client, path="/login"):
    page = client.get(path)
    return re.search(rb'name="csrf_token" value="([^"]+)"', page.data)[1].decode()


def register(client, email="someone@example.com"):
    data = dict(name="Case", email=email, password="long enough 123", csrf_token=token(client))
    assert client.post("/signup", data=data).location == "/login"
    assert client.post("/login", data=data).location == "/predictions"
    return {"X-CSRFToken": token(client, "/predictions")}


def test_access(app):
    c = app.test_client()
    assert c.get("/predictions").location == "/login"
    assert c.post("/login").status_code == 400
    assert c.post("/predictions", json={}, headers={"X-CSRFToken": token(c)}).status_code == 401
    headers = register(c)
    assert c.post("/logout", headers=headers).location == "/login"
    assert c.get("/history").location == "/login"


def test_batch(app):
    c = app.test_client()
    h = register(c)
    res = c.post("/predictions", headers=h, json={"reviewText": "bad delivery\nok\ngood"})
    assert res.json["counts"] == {"positive": 1, "neutral": 1, "negative": 1}
    assert res.json["results"][0]["topics"] == ["Delivery · negative"]
    with app.app_context():
        assert Run.query.one().counts == res.json["counts"]
    assert b"bad delivery" not in c.get("/history").data
    other = app.test_client()
    register(other, "other@example.com")
    assert b"first batch" in other.get("/history").data


def test_limits(app):
    c = app.test_client()
    h = register(c)
    for body in ([], {}, {"reviewText": 10}, {"reviewText": " "},
                 {"reviewText": "a\n"*501}, {"reviewText": "x"*5001}):
        assert c.post("/predictions", headers=h, json=body).status_code == 400
    assert len(c.post("/predictions", headers=h,
                      json={"reviewText": "x\n"*500}).json["results"]) == 500


def test_csv_and_contact(app):
    c = app.test_client()
    h = register(c)
    for text, status in [(b'content\n"ok, sure"\n', 200), (b'name\nwrong', 400),
                         (b'content\n\xff', 400)]:
        assert c.post("/predictions", headers=h, data={
            "file": (io.BytesIO(text), "test.csv")}).status_code == status
    c.post("/contact", headers=h, data={"message": "hello", "email": "test@example.com"})
    with app.app_context():
        assert Message.query.one().body == "hello"


def test_real_pipeline():
    model, metrics = load_model()
    assert set(model.classes_) == set(metrics["labels"])
    assert sum(map(sum, metrics["matrix"])) == metrics["test"]
    assert model.predict_proba(["not good", "excellent"]).shape == (2, 3)
    c = create_app(dict(TESTING=True, SQLALCHEMY_DATABASE_URI="sqlite://")).test_client()
    h = register(c)
    assert c.get("/about").status_code == 200
    assert c.post("/predictions", headers=h, json={"reviewText": "great\nbad"}).status_code == 200


def test_login_limit():
    c = create_app(dict(TESTING=True, SQLALCHEMY_DATABASE_URI="sqlite://")).test_client()
    data = dict(email="nobody@example.com", password="wrong", csrf_token=token(c))
    for _ in range(10):
        assert c.post("/login", data=data).location == "/login"
    assert c.post("/login", data=data).status_code == 429


def test_duplicate_signup(app):
    c = app.test_client()
    headers = register(c)
    c.post("/logout", headers=headers)
    response = c.post("/signup", data=dict(name="Other", email="Someone@example.com",
                                            password="long enough 456", csrf_token=token(c)))
    assert response.location == "/signup"
    assert b"could not be created" in c.get("/signup").data


def test_expected_labels_and_hybrid(app):
    c = app.test_client()
    h = register(c)
    def upload(text):
        return c.post("/predictions", headers=h, data={"file": (io.BytesIO(text), "data.csv")})
    assert upload(b"content,expected_sentiment\ngood,invalid").status_code == 400
    data = upload(b"content,expected_sentiment\ngreat but bad,mixed\nneither good nor bad,neutral\ngreat,negative\nok,").json
    assert data["evaluation"]["correct"] == 2
    assert data["evaluation"]["total"] == 3
    assert data["evaluation"]["matrix"][2][0] == 1
    assert data["results"][0]["confidence"] is None

def test_dashboard(app):
    c = app.test_client()
    register(c)
    page = c.get('/predictions')
    assert b'expected_sentiment' in page.data and b'id="evaluation"' in page.data
    assert c.get('/static/dashboard.js').status_code == 200
    assert b'Mixed' in c.get('/history').data

def test_workspace(app):
    c = app.test_client()
    h = register(c)
    assert c.get('/admin').status_code == 403
    assert c.post('/datasets',headers=h,json=dict(name='Example',rows=[['good','positive']])).status_code == 201
    assert b'Example' in c.get('/datasets').data
    assert c.post('/datasets/1/analyze',headers=h).json['evaluation']['correct'] == 1
    other = app.test_client()
    oh = register(other,'admin@example.com')
    assert other.post('/datasets/1/delete',headers=oh).status_code == 404
    assert other.post('/datasets/1/analyze',headers=oh).status_code == 404
    assert app.test_cli_runner().invoke(args=['grant-admin','admin@example.com']).exit_code == 0
    assert b'Example' in other.get('/admin').data
    assert other.post('/datasets/1/analyze',headers=oh).status_code == 404
    assert other.post('/datasets/1/delete',headers=oh).status_code == 302
    assert b'Example' not in c.get('/datasets').data

def test_explanations():
    from analysis_service import analyze
    r, other = analyze(['I love the camera but I hate the battery', 'not happy'])
    assert set(r['emotions']) == {'Joy','Anger'}
    assert len(r['topics']) == 2
    assert r['weights'] and abs(sum(r['probabilities'].values())-1)<.001
    assert 'Joy' not in other['emotions']


def test_transformer():
    import transformer as t
    vocab,p,scores = t.load_encoder()
    assert sum(scores[l]['support'] for l in t.LABELS) == load_model()[1]['test']
    x = t.encode(['good service', 'very bad'],vocab)
    pred = t.step(p,x)
    assert np.allclose(pred.sum(1),1)
    assert np.allclose(pred,t.step(p,x[:,:2]),atol=1e-5)
    assert t.predict(['great app'])[0] in t.LABELS

def test_reports(app):
    from openpyxl import load_workbook
    c = app.test_client()
    h = register(c)
    response = c.post('/predictions',headers=h,json={'reviewText':'bad delivery'})
    assert response.json['recommendations'][0]['rows'] == [1]
    data = {'rows':[['bad delivery','negative'],['=1+1','positive']]}
    pdf = c.post('/report/pdf',headers=h,json=data)
    assert pdf.data.startswith(b'%PDF')
    excel = c.post('/report/xlsx',headers=h,json=data)
    book = load_workbook(io.BytesIO(excel.data))
    assert book['Reviews']['B3'].data_type == 's'
    assert book['Reviews']['B3'].value == '=1+1'
    assert book['Summary']['A1'].value == 'Senti | Batch report'

def test_new_model_and_single_input():
    c = create_app(dict(TESTING=True, SQLALCHEMY_DATABASE_URI='sqlite://')).test_client()
    h = register(c)
    assert b'singleText' in c.get('/predictions').data
    res = c.post('/predictions',headers=h,json={'single':True,'reviewText':'Love it!\nSo useful.'})
    assert len(res.json['results']) == 1
    r = res.json['results'][0]
    assert set(r['probabilities']) == {'mixed','positive','negative','neutral'}
    assert r['sentiment'] == max(r['probabilities'],key=r['probabilities'].get)
    other = c.post('/predictions',headers=h,json={'reviewText':'1234'}).json['results'][0]
    assert other['status']=='uncertain'
    assert c.post('/report/pdf',headers=h,json={'rows':[['great value','positive']]}).data.startswith(b'%PDF')
