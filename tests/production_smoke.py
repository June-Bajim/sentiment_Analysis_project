"""Run against a freshly started disposable deployment only."""
from http.cookiejar import CookieJar
from urllib.request import build_opener, HTTPCookieProcessor, Request
from urllib.parse import urlencode
import secrets
import json
import re
import sys

base = sys.argv[1]
assert base.startswith("http://127.0.0.1:")
browser = build_opener(HTTPCookieProcessor(CookieJar()))
def get(route):
    with browser.open(base + route, timeout=120) as response:
        return response.read()

def post(route,data,csrf=None):
    if csrf:
        headers = {"Content-Type":"application/json","X-CSRFToken":csrf}
        payload = json.dumps(data).encode()
    else:
        headers = {}
        payload = urlencode(data).encode()
    with browser.open(Request(base+route,data=payload,headers=headers),timeout=180) as response:
        return response.read()

def token(html):
    return re.search(rb'name="csrf_token" value="([^"]+)"',html)[1].decode()

assert json.loads(get("/health")) == {"status":"ok"}
email = secrets.token_hex(8)+"@example.com"
account = dict(email=email,name="Container test",password=secrets.token_urlsafe(24))
post("/signup",dict(account,csrf_token=token(get("/signup"))))
dashboard = post("/login",dict(account,csrf_token=token(get("/login"))))
assert b"singleText" in dashboard
csrf = token(dashboard)
batch = "\n".join("My order is late but I love the product "+str(i) for i in range(500))
result = json.loads(post("/predictions",dict(reviewText=batch),csrf))
assert len(result["results"]) == 500 and sum(result["counts"].values()) == 500
assert result["results"][0]["transformer"]
rows = [["Wonderful support","positive"],["I hate this","negative"]]
assert json.loads(post("/datasets",dict(name="Smoke test",rows=rows),csrf))["saved"]
assert b"Smoke test" in get("/datasets")
assert b"MiniLM" in get("/about")
for fmt,signature in [("pdf",b"%PDF"),("xlsx",b"PK")]:
    assert post("/report/"+fmt,dict(rows=rows),csrf).startswith(signature)
print("Passed health, auth, 500 predictions, storage, model page and exports.")
