const puppeteer=require('puppeteer'),assert=require('node:assert/strict');
const base=process.env.CONSOLE_TEST_URL||'http://127.0.0.1:18768';
(async()=>{const browser=await puppeteer.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,args:['--no-sandbox']});try{
for(const language of ['zh','en']){
 const page=await browser.newPage();await page.setViewport({width:1440,height:1000});let job={status:'idle'},posts=0;const errors=[];
 page.on('pageerror',e=>errors.push(e.message));await page.setRequestInterception(true);
 page.on('request',async req=>{
  const path=new URL(req.url()).pathname;const reply=data=>req.respond({contentType:'application/json',body:JSON.stringify(data)});
  if(path.startsWith('/proxy/alignment/')){
    const response=await fetch(base+path.replace('/proxy/alignment','')+new URL(req.url()).search);
    const headers=Object.fromEntries(response.headers);
    if(headers['content-security-policy'])headers['content-security-policy']=headers['content-security-policy'].replace("frame-ancestors 'none'","frame-ancestors 'self'");
    return req.respond({status:response.status,headers,body:Buffer.from(await response.arrayBuffer())});
  }
  if(path==='/host')return req.respond({contentType:'text/html',body:`<iframe id="chapter-iframe" src="/proxy/alignment/?lang=${language}" style="width:1300px;height:1000px"></iframe>`});
  if(path==='/api/train/status')return reply(job);
  if(path==='/api/train/logs')return reply({job_id:job.id,lines:[],next_offset:0});
  if(path==='/api/train/start'){posts++;job={id:'test',status:'running',workflow:'dpo',started_at:Date.now()/1000};return reply(job);}
  if(path==='/api/train/stop'){job={...job,status:'stopped',return_code:-15};return reply(job);}
  if(path==='/api/health')return reply({status:'ok',hub_model:'/original/model',hub_model_source:'local'});
  if(path==='/api/gpus')return reply([{index:4,name:'GPU',memory_free_mb:20000}]);
  if(path==='/api/models/local')return reply([]);
  return req.continue();
 });
 await page.goto(base+'/?reset=1&lang='+language);await page.waitForFunction(()=>!document.querySelector('#start').disabled);
 assert.equal(await page.$eval('#standalone-header',e=>getComputedStyle(e).display),'flex');assert(await page.$('#lang-toggle'));
 await page.click('[data-workflow="dpo"]');await page.$eval('#learning-rate',e=>{e.value='0.00003';e.dispatchEvent(new Event('input',{bubbles:true}));});
 await page.$eval('#model',e=>{e.value='/custom/model';e.dispatchEvent(new Event('input',{bubbles:true}));});
 await page.click('#gpu-list input');await page.reload();await page.waitForFunction(()=>!document.querySelector('#start').disabled);
 assert.equal(await page.$eval('[data-workflow][aria-pressed="true"]',e=>e.dataset.workflow),'dpo');
 assert.equal(await page.$eval('#learning-rate',e=>e.value),'0.00003');assert.equal(await page.$eval('#model',e=>e.value),'/custom/model');
 await page.waitForFunction(()=>document.querySelector('#gpu-list input')?.checked);
 await page.click('#start');await page.waitForFunction(()=>document.querySelector('#standalone-reset').disabled);
 await page.reload();await page.waitForFunction(()=>document.querySelector('#standalone-reset').disabled);assert.equal(posts,1);
 await page.click('#stop');await page.waitForFunction(()=>!document.querySelector('#standalone-reset').disabled);
 page.once('dialog',d=>d.accept());await Promise.all([page.waitForNavigation(),page.click('#standalone-reset')]);
 await page.waitForFunction(()=>!document.querySelector('#start').disabled);assert.equal(await page.$eval('#learning-rate',e=>e.value),'0.00002');
 assert.equal(await page.$eval('[data-workflow][aria-pressed="true"]',e=>e.dataset.workflow),'sft');
 await page.screenshot({path:'/tmp/alignment-standalone-'+language+'.png'});
 await page.setViewport({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 await page.goto(base+'/host');await page.waitForFunction(()=>document.querySelector('iframe').contentDocument?.querySelector('#standalone-header'));
 const frame=page.frames().find(f=>f.url().includes('/?lang='));assert.equal(await frame.$eval('#standalone-header',e=>getComputedStyle(e).display),'none');
 assert.equal(await frame.$('#lang-toggle'),null);assert.equal(posts,1);assert.deepEqual(errors,[]);
 console.log('PASS '+language+': independent header, draft/GPU/method restore, task reconnect, reset, embedded Hub header, mobile');await page.close();
}
}finally{await browser.close();}})().catch(e=>{console.error(e);process.exit(1)});
