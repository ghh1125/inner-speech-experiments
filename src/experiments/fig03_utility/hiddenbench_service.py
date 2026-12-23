"""Provider adapter and local response cache for the stand-alone HiddenBench run."""
import hashlib
import json
import sqlite3
import threading
import time

import httpx

DEEPSEEK_API_MODEL = "deepseek-v4.1-flash-1017"
DEEPSEEK_PROVIDER_VERSION = "deepseek-v4-1-flash-261017"
MODELS=("deepseek-v4.1-flash","qwen3.8-flash")
URL="https://token.fncompute.com/v1/chat/completions"


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


class Service:
    def __init__(self,out,key,*,routes=None,expected_versions=None):
        self.routes=dict(routes or {})
        self.expected_versions=dict(expected_versions or {})
        self.http=httpx.Client(timeout=httpx.Timeout(115,connect=20),follow_redirects=False,
                               headers={"Authorization":"Bearer "+key},limits=httpx.Limits(max_connections=80,max_keepalive_connections=72))
        self.slots={m:threading.BoundedSemaphore(26) for m in MODELS}
        self.db=sqlite3.connect(out/"calls.sqlite",check_same_thread=False)
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute("create table if not exists calls(k text primary key, model text, label text, req_hash text, result text)")
        self.lock=threading.Lock()
        self.fatal=threading.Event()
        self.failure=None
    def call(self,model,label,msgs,schema=None,limit=384):
        for cap in (limit, 2*limit, 4*limit):
            item=self._call_once(model,label,msgs,schema,cap)
            if item["finish"]!="length":
                return item
        raise RuntimeError("Response still truncated after the common cap-retry policy")

    def _call_once(self,model,label,msgs,schema,limit):
        body=dict(model=model,messages=msgs,temperature=0,stream=False,max_tokens=limit)
        if model==MODELS[0]:
            body["thinking"]={"type":"disabled"}
        else:
            body["enable_thinking"]=False
        if schema:
            body["response_format"]={"type":"json_schema","json_schema":{"name":"reply","strict":True,"schema":schema}}
        # Keep the experimental arm in the checkpoint key across verified aliases.
        logical_hash=digest(body)
        k=digest([model,label,logical_hash])
        with self.lock:
            hit=self.db.execute("select result from calls where k=?",(k,)).fetchone()
        if hit:
            return json.loads(hit[0])
        requested=self.routes.get(model,model)
        body["model"]=requested
        req_hash=digest(body) if requested!=model else logical_hash
        for attempt in range(6):
            with self.slots[model]:
                if self.fatal.is_set():raise RuntimeError(self.failure)
                try:
                    res=self.http.post(URL,json=body)
                    if res.status_code in (401,402,403):
                        self.failure=f"Provider HTTP {res.status_code}"
                        self.fatal.set()
                        raise RuntimeError(self.failure)
                    if res.status_code not in (408,429,500,502,503,504,524):
                        if res.status_code!=200:
                            err=res.json().get("error",{})
                            raise RuntimeError(f"HTTP {res.status_code} {str(err.get('code',''))[:80]} {str(err.get('message',''))[:160]}")
                        data=res.json()
                        expected=self.expected_versions.get(model)
                        if expected is not None and data.get("model")!=expected:
                            self.failure=f"Unexpected provider model for {requested}: {data.get('model')!r}, expected {expected!r}"
                            self.fatal.set()
                            raise RuntimeError(self.failure)
                        ch=data["choices"][0];usage=data.get("usage",{})
                        prompt_tokens=usage.get("prompt_tokens")
                        if not isinstance(prompt_tokens,int) or prompt_tokens<=0:
                            raise RuntimeError("Provider omitted native prompt-token usage")
                        item=dict(text=(ch["message"].get("content") or "").strip(), finish=ch.get("finish_reason"),
                                  context=prompt_tokens, response_tokens=usage.get("completion_tokens"),
                                  model=data.get("model"), requested_model=requested, request_id=data.get("id"))
                        with self.lock:
                            self.db.execute("insert or ignore into calls values(?,?,?,?,?)",(k,model,label,req_hash,json.dumps(item,ensure_ascii=False)))
                            self.db.commit()
                        return item
                    status=res.status_code
                except httpx.TransportError as e:
                    status=type(e).__name__
            time.sleep(min(22,2**attempt))
        raise RuntimeError(f"Repeated transport failure {status} for {model}")
