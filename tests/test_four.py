import numpy as np
from scipy.special import log_softmax
from benchmarks import load_benchmarks
from four_data import check, partitions
from minilm import WIDTH, RANK, gradients, forward


def test_benchmark_separation():
    assert len(load_benchmarks()[1]) == 200
    data = partitions(True)
    check(data)
    assert sum(l=="neutral" for _,l,_ in data["fit"]) >= 1000


def test_adapter_gradient():
    rng = np.random.default_rng(309)
    p = dict(adapter=rng.normal(size=(RANK,WIDTH))*.01,head=rng.normal(size=(WIDTH,4))*.03,
             gain=np.ones(WIDTH),bias=np.zeros(WIDTH),offset=np.zeros(4))
    x = rng.normal(size=(3,8,WIDTH))
    a = rng.normal(size=(3,8,RANK))
    pool = np.full((3,8,1),1/8)
    y = np.array([1,0,2])
    grad = gradients(p,x,a,pool,y,np.ones(4))
    def objective():
        return -log_softmax(forward(p,x,a,pool)[0],axis=1)[np.arange(3),y].mean()
    for name,weights in p.items():
        direction = rng.normal(size=weights.shape)
        weights += 1e-6*direction
        high = objective()
        weights -= 2e-6*direction
        low = objective()
        weights += 1e-6*direction
        assert np.isclose((high-low)/2e-6,(grad[name]*direction).sum(),atol=1e-6)


def test_negation_and_contrast():
    from contextual import cues,clauses
    assert cues("not helpful") == {"negative"}
    assert cues("not bad") == {"positive"}
    assert cues("never crashes") == {"positive"}
    assert cues("no issues with setup") == {"positive"}
    assert clauses("Great display, however the speakers are poor") == ["Great display","the speakers are poor"]
    assert cues("This update does not work") == {"negative"}


def test_temperature_scaling():
    from calibrate import temperature, losses
    from four_data import LABELS
    logits = np.eye(4)*9
    y = [LABELS[0],LABELS[3],LABELS[2],LABELS[3]]
    temp = temperature(logits,y)
    assert temp>1 and losses(logits,y,temp)["nll"] < losses(logits,y,1)["nll"]
    assert np.array_equal(logits.argmax(1),(logits/temp).argmax(1))

def test_review_flags():
    from analysis_service import review_status
    assert review_status([.52,.22,.18,.08],"a sentence")
    assert review_status([.61,.38,.01,0],"a sentence")
    assert not review_status([.91,.03,.04,.02],"a sentence")


def test_locked_results_through_api():
    import csv
    import io
    import re
    from app1 import create_app
    from benchmarks import ROOT
    from models import db,User
    app = create_app(dict(TESTING=True,SQLALCHEMY_DATABASE_URI="sqlite://"))
    with app.app_context():
        db.session.add(User(name="Local",email="test@example.com",password="unused"))
        db.session.commit()
    c = app.test_client()
    with c.session_transaction() as session:
        session['user_id']=1
    page = c.get("/predictions").data
    token = re.search(rb'name="csrf_token" value="([^"]+)"',page)[1].decode()
    for name in ["senti_100","unseen_100"]:
        with (ROOT/(name+"_comparison.csv")).open(encoding="utf-8-sig") as f:
            expected = list(csv.DictReader(f))
        response = c.post("/predictions",headers={"X-CSRFToken":token},
                          data={"file":(io.BytesIO((ROOT/(name+".csv")).read_bytes()),"batch.csv")})
        assert response.status_code == 200
        result = response.json
        assert result["evaluation"]["total"] == 100
        assert [r["sentiment"] for r in result["results"]] == [r["upgraded"] for r in expected]
        assert [r["status"] for r in result["results"]] == [r["status"] for r in expected]
        assert sum(result["counts"].values()) == 100
