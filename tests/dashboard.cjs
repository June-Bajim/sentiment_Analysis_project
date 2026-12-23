// Run only against the disposable SQLite test instance on port 8081.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({channel:"msedge",headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:900}});
    page.setDefaultTimeout(60000);
    page.on("response",r=>{if(r.status()>=400)console.error(r.url());}); page.on("pageerror",e=>console.error(e));
    page.on("console",m=>{ if(m.type()==="error") console.error(m.text()); });
    const email = "preview"+Date.now()+"@example.com";
    await page.goto("http://127.0.0.1:8081/signup");
    await page.fill('[name=name]', "Preview");
    for(const path of ["login","predictions"]) {
      await page.fill('[name=email]',email);
      await page.fill('[name=password]', "local preview only");
      await page.click(".auth button");
      await page.waitForURL("**/"+path);
    }
    await page.setInputFiles("#file","sentiment_test.csv");
    await page.fill("#singleText","My new order arrived.\nI love this!");
    await page.click("#single button");
    await page.waitForSelector("#singleResult .chip");
    assert.equal(await page.locator("#rows tr").count(),0);
    await page.fill("#singleText","1234");
    await page.click("#single button");
    await page.waitForSelector("#singleResult .uncertain");
    await page.click("#batch button");
    await page.waitForSelector("#rows tr");
    console.log(await page.innerText("#evaluation"));
    assert.equal(await page.locator("#rows tr").count(),18);
    await page.screenshot({path:".venv/dashboard.png"});
    await page.click('[data-label=mixed]');
    const n = parseInt(await page.innerText('[data-label=mixed] b'));
    assert.equal(await page.locator("#rows tr").count(),n);
    const wrong = await page.locator("#rows .miss").count();
    await page.selectOption("#errors","miss");
    assert.equal(await page.locator("#rows tr").count(),wrong);
    await page.selectOption("#filter","");
    await page.selectOption("#errors","uncertain");
    assert.equal(await page.locator("#rows tr").count(),await page.locator("#rows .uncertain").count());
    await page.selectOption("#errors","");
    for(const id of ["pdf","xlsx","download"]){
      const [file] = await Promise.all([page.waitForEvent("download"),page.click("#"+id)]);
      assert.equal(await file.failure(),null);
      console.log(file.suggestedFilename());
    }
    await page.fill("#name","Preview batch");
    await page.click("#save button");
    await page.getByText("Saved under Datasets.").waitFor();
    await page.click('a[href="/datasets"]');
    await page.getByText("Preview batch").click();
    await page.waitForSelector("#rows tr");
    await page.setViewportSize({width:375,height:810});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    console.log("Dashboard checks passed");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
