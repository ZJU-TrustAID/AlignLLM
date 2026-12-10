/* Runs before the console; external script keeps the strict CSP intact. */
'use strict';
if(embedded())document.documentElement.classList.add('hub-embedded');
if(new URLSearchParams(location.search).get('reset')==='1'){
  for(const key of ['alignment.training.v1','alignment.environment.collapsed.v1']){
    try{localStorage.removeItem(key);}catch{}
  }
}
