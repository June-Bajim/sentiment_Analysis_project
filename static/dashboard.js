const $ = id => document.getElementById(id);
let results = [], visible = [];
function add(parent, tag, text, cls="") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = cls;
  parent.append(node);
  return node;
}
const pct = n => (100*n).toFixed(1)+"%";
const wrong = r => r.expected && r.expected !== r.sentiment;
function render() {
  const q = $("query").value.trim().toLowerCase(), label = $("filter").value;
  visible = results.filter(r => {
    if ((label && r.sentiment !== label) || ![r.review,...r.topics,...r.emotions].join(" ").toLowerCase().includes(q)) return false;
    switch ($("errors").value) {
      case "miss": return wrong(r);
      case "high": return wrong(r) && r.confidence >= 80;
      case "uncertain": return r.status==="uncertain";
      case "low": return r.confidence != null && r.confidence < 60;
      default: return true;
    }
  });
  $("shown").textContent = visible.length+" of "+results.length+" reviews";
  $("rows").replaceChildren();
  for (const r of visible) {
    const tr = $("rows").insertRow();
    if (wrong(r)) tr.className = "miss";
    const cell = tr.insertCell();
    add(cell,"div",r.review);
    if(r.status==="uncertain") add(cell,"span","Uncertain · Check manually","chip uncertain");
    const detail = add(cell,"details","");
    add(detail,"summary",r.reason);
    add(detail,"p",r.warning ? "No matching TF-IDF terms" : "TF-IDF model · "+r.base+" · "+(r.terms || []).join(", "));
    add(detail,"p",Object.entries(r.probabilities).map(([k,v])=>k+" "+pct(v)).join(" · "));
    add(detail,"p","MiniLM · "+(r.transformer || "Unavailable"));
    if(r.weights?.length) {
      add(detail,"b","Term contributions · "+r.base+" vs "+r.against);
      for(const [word,v] of r.weights) add(detail,"div",word+"  "+(v>0?"+":"")+v,v>0?"positive":"negative");
    }
    add(detail,"p","Emotion cues · "+(r.cues.join(", ") || "None detected"));
    for(const c of r.clauses) add(detail,"p",c.label+" · "+c.text);
    add(tr.insertCell(),"span",r.sentiment,"chip "+r.sentiment);
    tr.insertCell().textContent = r.expected || "—";
    tr.insertCell().textContent = r.confidence == null ? "Rule" : r.confidence+"%";
    tr.insertCell().textContent = r.emotions.join(", ") || "—";
    tr.insertCell().textContent = r.topics.join(", ") || "—";
  }
}
function evaluate(e) {
  const el = $("evaluation");
  el.hidden = !e;
  el.replaceChildren();
  if (!e) return;
  add(el,"small","LABEL CHECK · "+e.total+" LABELED");
  add(el,"h2",pct(e.correct/e.total)+" accuracy · "+(e.total-e.correct)+" errors");
  const grid = add(el,"div","","grid");
  function table(title,headers) {
    const div = add(grid,"div","","scroll");
    add(div,"h3",title);
    const t = add(div,"table","");
    const row = t.insertRow();
    headers.forEach(h => add(row,"th",h));
    return t;
  }
  const matrix = table("Expected rows · predicted columns",["Label",...e.labels]);
  const scores = table("Classification scores",["Label","Precision","Recall","F1"]);
  e.labels.forEach((l,i)=>{
    const row = matrix.insertRow();
    add(row,"th",l);
    e.matrix[i].forEach((n,j)=>add(row,"td",n,i===j?"hit":n?"miss":""));
  });
  for (const l of [...e.labels,"macro avg"]) {
    const s = e.report[l];
    if (!s) continue;
    const row = scores.insertRow();
    add(row,"th",l);
    for(const k of ["precision","recall","f1-score"]) add(row,"td",pct(s[k]));
  }
}
function show(data) {
  results = data.results;
  $("query").value = $("filter").value = $("errors").value = "";
  $("total").textContent = results.length+" reviews";
  document.querySelectorAll("[data-label]").forEach(btn=>{
    const n = data.counts[btn.dataset.label] || 0;
    btn.querySelector("b").textContent = n+" · "+pct(n/results.length);
    btn.nextElementSibling.value = n*100/results.length;
    btn.onclick = () => {
      $("filter").value = btn.dataset.label;
      render();
      $("shown").scrollIntoView();
    };
  });
  $("saved").textContent = "Saving stores review text and labels. Only the owner can open them.";
  $("reportStatus").textContent = "";
  $("actions").replaceChildren();
  if(!data.recommendations.length) add($("actions"),"p","No negative signals detected.");
  for(const item of data.recommendations) {
    const evidence = add($("actions"),"details","");
    add(evidence,"summary",item.topic+" · "+item.rows.length+" reviews — "+item.action);
    for(const i of item.rows) add(evidence,"p","#"+i+" · "+results[i-1].review);
  }
  $("insights").replaceChildren();
  for(const [title,key] of [["Aspect sentiment","topics"],["Emotion cues","emotions"]]) {
    const card = add($("insights"),"section","");
    add(card,"h2",title);
    const counts = new Map();
    for(const r of results) for(const tag of new Set(r[key])) counts.set(tag,(counts.get(tag)||0)+1);
    if(!counts.size) add(card,"p","No matching cues found.");
    for(const [tag,n] of [...counts].sort((a,b)=>b[1]-a[1])) {
      const btn = add(card,"button",tag+" · "+n,"tag");
      btn.onclick = ()=>{ $("query").value=tag; render(); $("shown").scrollIntoView(); };
    }
  }
  evaluate(data.evaluation);
  const labeled = results.filter(r=>r.expected);
  if (labeled.length && results[0].transformer) {
    const score = key => pct(labeled.filter(r=>r[key]===r.expected).length/labeled.length);
    add($("evaluation"),"p","Base accuracy on "+labeled.length+" labels · Logistic regression "+score("base")+" · MiniLM "+score("transformer"));
  }
  render();
  $("output").hidden = false;
}
for(const id of ["filter","query","errors"]) $(id).oninput = render;
const csrf = $("batch").elements.csrf_token.value;
$("batch").onsubmit = async event => {
  event.preventDefault();
  const file = $("file").files[0];
  const headers = {"X-CSRFToken":csrf};
  let body;
  if(file) {
    body = new FormData();
    body.append("file",file);
  } else {
    headers["Content-Type"]="application/json";
    body = JSON.stringify({reviewText:$("reviews").value});
  }
  const button = event.target.querySelector("button");
  button.disabled = true;
  $("status").textContent = "Analyzing…";
  try {
    const response = await fetch("/predictions",{method:"POST",headers,body});
    const data = await response.json().catch(()=>({}));
    if(!response.ok) throw Error(data.error || ({413:"File exceeds 12 MB.",429:"Try again in one minute.",400:"Refresh and sign in again."})[response.status] || "Analysis unavailable.");
    show(data);
    $("status").textContent = "";
  } catch(error) { $("status").textContent = error.message; }
  finally { button.disabled = false; }
};
function download(blob,name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$("download").onclick = () => {
  function quote(value) {
    let text = String(value ?? "");
    if (/^\s*[=+@-]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"','""') + '"';
  }
  const lines = visible.map(r=>[r.review,r.expected,r.sentiment,r.base,r.transformer,r.confidence,r.status,r.reason,r.emotions.join(", "),r.topics.join(", ")].map(quote).join(","));
  lines.unshift("content,expected_sentiment,sentiment,base,transformer,confidence_percent,status,reason,emotions,topics");
  download(new Blob(["\uFEFF"+lines.join("\r\n")],{type:"text/csv;charset=utf-8"}),"sentiment.csv");
};

async function postJSON(url, payload) {
  const response = await fetch(url,{method:"POST",headers:{"X-CSRFToken":csrf,"Content-Type":"application/json"},body:JSON.stringify(payload)});
  if(!response.ok) throw Error("Request failed ("+response.status+"). Check your input and session.");
  return response;
}
const inputs = () => results.map(r=>[r.review,r.expected]);
$("save").onsubmit = async e => {
  e.preventDefault();
  try {
    await postJSON("/datasets",{name:$("name").value,rows:inputs()});
    $("saved").textContent = "Saved under Datasets.";
  } catch(error) { $("saved").textContent = error.message; }
};
const dataset = new URLSearchParams(location.search).get("dataset");
if(dataset && /^\d+$/.test(dataset)) {
  $("status").textContent = "Loading dataset…";
  postJSON("/datasets/"+dataset+"/analyze",{}).then(r=>r.json()).then(data=>{
    show(data);
    $("status").textContent = "Reanalyzed saved dataset.";
  }).catch(e=>$("status").textContent=e.message);
}

for(const fmt of ["pdf","xlsx"]) $(fmt).onclick = async () => {
  $(fmt).disabled = true;
  $("reportStatus").textContent = "Generating report…";
  try {
    const response = await postJSON("/report/"+fmt, {rows:inputs()});
    download(await response.blob(), "senti-report."+fmt);
    $("reportStatus").textContent = "Report ready.";
  } catch(e) { $("reportStatus").textContent=e.message; }
  finally { $(fmt).disabled=false; }
};

$("single").onsubmit = async event => {
  event.preventDefault();
  const box = $("singleResult");
  const text = $("singleText").value.trim();
  if(!text) { box.textContent="Enter a review first."; return; }
  const button = event.target.querySelector("button");
  button.disabled=true;
  box.textContent="Checking sentiment…";
  try {
    const res = await postJSON("/predictions",{reviewText:text,single:true});
    const r = (await res.json()).results[0];
    box.replaceChildren();
    add(box,"span",r.sentiment+" · "+r.confidence+"%","chip "+r.sentiment);
    if(r.uncertainty) add(box,"span","Uncertain · "+r.uncertainty,"chip uncertain");
    add(box,"p",Object.entries(r.probabilities).map(([l,p])=>l+" "+pct(p)).join(" · "));
    if(r.topics.length) add(box,"div",r.topics.join(" / "));
  } catch(e) {box.textContent=e.message;}
  finally {button.disabled=false;}
};
$("singleText").oninput = ()=> $("singleResult").textContent = "";
