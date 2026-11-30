#!/usr/bin/env python3
"""Collect permitted public pages for local study; respects robots.txt, no bypasses."""
import argparse, hashlib, json, re, time
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
import requests
from bs4 import BeautifulSoup

UA='MEIKURAL-Academic-Study/1.0'
SEEDS=['https://tanarang.com/raag-index/','https://ragajunglism.org/ragas/','https://tanarang.com/glossary-of-terms-in-hindustani-classical-music/','https://ragajunglism.org/ragas/glossary/']
PRIORITY={'shree','shri','jog','malhar','miyan-malhar','miyan-ki-malhar','lalit','todi','marwa','bhairavi','sohini','sohani','yaman','puriya','bhairav'}

def canonical(url):
 p=urlsplit(url); return urlunsplit(('https',p.netloc.lower().removeprefix('www.'),p.path.replace('/wordpress/','/').rstrip('/')+'/', '', ''))

def allowed_link(url):
 p=urlsplit(url); path=p.path.strip('/')
 return (p.netloc=='tanarang.com' and (path.startswith('raag-') or 'glossary-of-terms' in path or path=='swar-notation')) or (p.netloc=='ragajunglism.org' and re.fullmatch(r'ragas/[a-z0-9-]+',path) is not None)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=Path('data/v4/knowledge/web_text')); ap.add_argument('--limit',type=int,default=40); ap.add_argument('--delay',type=float,default=1.5); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
 s=requests.Session(); s.headers['User-Agent']=UA; robots={}; last={}; failures=[]; visited=set(); saved=[]
 def fetch(url):
  host=urlsplit(url).netloc
  if host not in robots:
   rp=RobotFileParser(); rp.set_url(f'https://{host}/robots.txt')
   try:
    rr=s.get(rp.url,timeout=12)
    if rr.status_code==404: rp.parse([])
    elif rr.ok: rp.parse(rr.text.splitlines())
    else: raise RuntimeError(f'robots HTTP {rr.status_code}')
    robots[host]=rp
   except Exception as e: robots[host]=None; raise RuntimeError(f'robots unavailable: {e}')
  rp=robots[host]
  if rp is None or not rp.can_fetch(UA,url): raise RuntimeError('robots.txt disallows or unavailable')
  delay=max(args.delay,rp.crawl_delay(UA) or rp.crawl_delay('*') or 0)
  time.sleep(max(0,delay-(time.monotonic()-last.get(host,0))))
  last[host]=time.monotonic(); r=s.get(url,timeout=20,allow_redirects=False)
  if r.is_redirect: raise RuntimeError('redirect skipped; use canonical URL')
  r.raise_for_status(); return BeautifulSoup(r.content,'html.parser')
 def visit(url):
  url=canonical(url)
  if url in visited: return []
  visited.add(url)
  try:
   soup=fetch(url)
   title=(soup.title.get_text(' ',strip=True) if soup.title else url)
   body=soup.select_one('main, article, .entry-content, #content') or soup.body
   if body is None: raise ValueError('no page body')
   links=[canonical(urljoin(url,a['href'])) for a in body.select('a[href]') if a['href'].startswith(('https://','http://','/'))]
   for x in body.select('script,style,nav,footer,header,aside,form,iframe,button,noscript'): x.decompose()
   # Keep notation case and inline markup that may distinguish musical notes.
   for x in body.select('sup,sub,u'):
    if x.parent is not None: x.replace_with(f'[{x.name}:{x.get_text("",strip=True)}]')
   lines=[]
   for x in body.select('h1,h2,h3,h4,h5,h6,p,li,tr'):
    if x.find_parent(['p','li','tr']): continue
    if x.name=='tr': line=' | '.join(c.get_text(' ',strip=True) for c in x.find_all(['td','th'],recursive=False))
    else: line=x.get_text(' ',strip=True)
    if line: lines.append(line)
   content='\n'.join(lines) or body.get_text('\n',strip=True)
   if len(content)<100: raise ValueError('insufficient extracted text')
   slug=re.sub(r'[^a-z0-9]+','_',urlsplit(url).path.lower()).strip('_') or 'index'
   name=f'{urlsplit(url).netloc.split(".")[0]}_{slug}_{hashlib.sha256(url.encode()).hexdigest()[:8]}'
   dest=args.out/(name+'.txt'); dest.write_text(f'Title: {title}\nSource URL: {url}\nReview status: unreviewed web extraction; notation may require visual verification.\n\n{content}\n',encoding='utf-8'); saved.append({'source_id':name,'title':title,'url':url,'file':str(dest)}); print('OK',dest,flush=True)
   return links
  except Exception as e: failures.append({'url':url,'error':str(e)}); print('SKIP',url,e,flush=True); return []
 links=[]
 for seed in SEEDS: links.extend(visit(seed))
 candidates={u for u in links if allowed_link(u) and u not in visited}
 def rank(u):
  slug=urlsplit(u).path.strip('/').split('/')[-1].removeprefix('raag-'); return (slug not in PRIORITY, u)
 for u in sorted(candidates,key=rank)[:args.limit]: visit(u)
 (args.out/'manifest.json').write_text(json.dumps({'sources':saved,'failures':failures},ensure_ascii=False,indent=2),encoding='utf-8')
 print(f'Saved {len(saved)} text files; skipped {len(failures)}. Review manifest.json.',flush=True)
if __name__=='__main__': main()
