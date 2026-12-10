// Actual path/configuration endpoints; never starts training or downloads models.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const base=process.env.CONSOLE_TEST_URL||'http://127.0.0.1:19068';
const root=path.resolve(__dirname,'..');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,args:['--no-sandbox']});
 try{
  for(const embedded of [false,true])for(const language of ['zh','en']){
   const page=await browser.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
   await page.addInitScript(()=>localStorage.clear());
   await page.route('**/*',async route=>{
    const url=new URL(route.request().url());
    if(url.origin!==base)return route.abort();
    if(url.pathname==='/relative-host')return route.fulfill({contentType:'text/html',body:`<script>window.messages=[];addEventListener('message',e=>messages.push(e.data));</script><iframe id="chapter-iframe" style="width:1400px;height:1500px" src="/proxy/alignment/?lang=${language}"></iframe>`});
    if(url.pathname.endsWith('/api/gpus'))return route.fulfill({json:[]});
    assert(!url.pathname.endsWith('/api/train/start'));
    if(url.pathname.startsWith('/proxy/alignment/')){
     const response=await route.fetch({url:base+url.pathname.replace('/proxy/alignment','')+url.search});
     const headers=response.headers();
     if(headers['content-security-policy'])headers['content-security-policy']=headers['content-security-policy'].replace("frame-ancestors 'none'","frame-ancestors 'self'");
     return route.fulfill({response,headers});
    }
    return route.continue();
   });
   await page.goto(base+(embedded?'/relative-host':'/?lang='+language));
   const frame=embedded?page.frameLocator('#chapter-iframe'):page;
   await frame.locator('#start:not([disabled])').waitFor();
   await frame.locator('#model').evaluate(el=>{el.value='./models/relative-base';el.dispatchEvent(new Event('input',{bubbles:true}));});
   await frame.locator('body').evaluate(()=>{
    datasets.sft={id:'examples/data/instruction.jsonl',type:'json',split:'train'};
    renderDatasets();showPreview();
   });
   const result=await frame.locator('body').evaluate(()=>api('api/train/paths',payload()));
   assert.equal(result.model_entry.path,path.join(root,'models/relative-base'));
   assert.equal(result.output_dir,path.join(root,'models/relative-base/aligned/sft'));
   assert.equal(await frame.locator('#model').getAttribute('placeholder'),'./models/Qwen2.5-7B-Instruct');
   const validated=await frame.locator('body').evaluate(()=>api('api/train/validate',payload()));
   assert.deepEqual(validated.stages,['sft']);
   if(embedded){
    await page.waitForFunction(()=>messages.some(m=>m.type==='trustllm-hub-env'));
    const messages=await page.evaluate(()=>window.messages.filter(m=>m.type==='trustllm-hub-env'));
    assert(messages.some(m=>m.models.base.path===path.join(root,'models/relative-base')));
    assert(!messages.some(m=>m.models.base.path==='./models/relative-base'));
   }
   await page.goto(base+'/demo?lang='+language);
   assert.equal(await page.locator('#demo-model').inputValue(),'');
   assert.equal(await page.locator('#demo-model').getAttribute('placeholder'),'./models/<model>');
   assert.deepEqual(errors,[]);await page.close();
  }
  console.log('PASS relative model/data paths, real validation, normalized Hub messages, bilingual standalone/iframe and portable legacy Demo.');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
