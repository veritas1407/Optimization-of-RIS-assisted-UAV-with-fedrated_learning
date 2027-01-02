import {createRequire} from 'module';const {chromium}=createRequire(import.meta.url)('/opt/node22/lib/node_modules/playwright');
import fs from 'fs';const [,,out,ts,q='']=process.argv;fs.mkdirSync(out,{recursive:true});
const p=new URLSearchParams(q),W=+(p.get('w')||1080),H=+(p.get('h')||1350);
const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--allow-file-access-from-files']});
const pg=await b.newPage({viewport:{width:W,height:H},deviceScaleFactor:+(p.get('dsf')||1)});pg.on('console',m=>/rror/.test(m.text())&&console.log(m.text().slice(0,900)));pg.on('pageerror',e=>console.log('ERR',e.message));
await pg.goto('file://'+process.cwd()+'/index.html?'+q);await pg.waitForFunction('window.READY',{timeout:120000});
const fps=30;let list=ts.startsWith('r')?(([a,n,k])=>{const l=[];for(let i=+a;i<+n;i+=+k)l.push(i);return l})(ts.slice(1).split(',')):null;
const t0=Date.now();
if(list)for(const f of list){const fn=`${out}/${String(f).padStart(5,'0')}.jpg`;if(fs.existsSync(fn))continue;await pg.evaluate(t=>renderAt(t),f/fps);fs.writeFileSync(fn+'.tmp',await pg.screenshot({type:'jpeg',quality:96}));fs.renameSync(fn+'.tmp',fn)}
else for(const t of ts.split(',')){await pg.evaluate(([t,c])=>renderAt(t,{clean:c}),[+t,p.has('clean')]);await pg.screenshot({path:`${out}/t${t}.${p.get('png')?'png':'jpg'}`,...(p.get('png')?{}:{quality:90,type:'jpeg'})})}
console.log('done',(Date.now()-t0)/1000);await b.close();
