'use strict';

renderLangToggle('language-switch');
// Preserve language when opening another toolkit page, including from an iframe.
for (const link of document.querySelectorAll('a[href]')) {
  const href = link.getAttribute('href');
  if (/^(guide|console(?:\.html)?|index\.html|demo(?:\.html)?)$/.test(href)) {
    const url = new URL(href, location.href);
    url.searchParams.set('lang', lang());
    link.href = url.href;
  }
}

const standaloneHeader=document.getElementById('standalone-header');
if(standaloneHeader){
  standaloneHeader.hidden=embedded();
  document.getElementById('standalone-reset').addEventListener('click',()=>{
    if(!confirm(t('app.reset.confirm')))return;
    window.dispatchEvent(new Event('alignment:reset'));
    const url=new URL(location.href);url.searchParams.set('reset','1');location.assign(url.href);
  });
  window.addEventListener('load',()=>{
    const url=new URL(location.href);if(url.searchParams.get('reset')==='1'){url.searchParams.delete('reset');history.replaceState(null,'',url.href);}
  });
}
