// Optional live-browser check: start Studio and a fresh headless Chrome on debugging port9229.
import {writeFileSync} from 'node:fs';
const tabs=await(await fetch('http://127.0.0.1:9229/json/list')).json();
const page=tabs.find(t=>t.type==='page'&&t.url.startsWith('http://127.0.0.1:8769'));
if(!page)throw Error('Open the V4 Studio in the isolated debugging browser first');
const ws=new WebSocket(page.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
let sequence=0;const pending=new Map(),errors=[];
ws.onmessage=e=>{const v=JSON.parse(e.data);if(v.method==='Runtime.exceptionThrown')errors.push(v.params.exceptionDetails.text);if(v.id){const p=pending.get(v.id);pending.delete(v.id);if(v.error)p.reject(Error(v.error.message));else p.resolve(v.result);}};
function send(method,params={}){return new Promise((resolve,reject)=>{const id=++sequence;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));});}
async function evaluate(expression){const v=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(v.exceptionDetails)throw Error(v.exceptionDetails.text);return v.result.value;}
await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
await send('Page.reload',{ignoreCache:true});
for(let i=0;i<40;i++){if(await evaluate('document.querySelector("#recording")?.options.length>0'))break;await new Promise(r=>setTimeout(r,250));}
await evaluate('document.querySelector("#recording").value="hf-2c27fa7321d20f2802883193";document.querySelector("#recording").dispatchEvent(new Event("change"));document.querySelector("#encoder").value="D128";document.querySelector("#start").value="0";document.querySelector("#end").value="5";document.querySelector("[data-tool=waveform]").click();');
let status='';
for(let i=0;i<60;i++){status=await evaluate('document.querySelector("#job-status").textContent');if(status==='complete'||status==='Needs attention')break;await new Promise(r=>setTimeout(r,500));}
if(status!=='complete')throw Error('Live waveform job did not complete: '+status);
for(let i=0;i<20;i++){if(await evaluate('document.querySelector("#evidence img")?.naturalWidth>0'))break;await new Promise(r=>setTimeout(r,200));}
if(!(await evaluate('document.querySelector("#evidence img")?.naturalWidth>0')))throw Error('Evidence image did not render');
if(await evaluate('document.querySelector("#encoder").value')!=='D128')throw Error('Encoder selection did not persist');
await evaluate('window.scrollTo(0,0)');
let shot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
writeFileSync('AI_system_v4/artifacts/verification/studio_desktop_live.png',Buffer.from(shot.data,'base64'));
await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
await new Promise(r=>setTimeout(r,300));
if(await evaluate('document.documentElement.scrollWidth>window.innerWidth+1'))throw Error('Mobile horizontal overflow');
shot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
writeFileSync('AI_system_v4/artifacts/verification/studio_mobile_live.png',Buffer.from(shot.data,'base64'));
if(errors.length)throw Error('Browser runtime errors: '+JSON.stringify(errors));
console.log(JSON.stringify({status:'passed',encoder_selection:'D128',waveform_job:'complete',image_rendered:true,mobile_horizontal_overflow:false,browser_runtime_errors:errors.length}));
await send('Browser.close');
ws.close();
