// Byte-level BPE using the same vocabulary and merge ranks as training.
class StoryTokenizer {
  constructor(spec) {
    this.vocab = spec.model.vocab;
    this.inverse = Object.fromEntries(Object.entries(this.vocab).map(([k,v]) => [v,k]));
    this.ranks = new Map(spec.model.merges.map((pair,i) => [pair.join("\0"),i]));
    const bytes = [...Array(256).keys()].filter(b => (b>=33 && b<=126)||(b>=161 && b<=172)||(b>=174));
    const chars = [...bytes]; let n=0;
    for(let b=0;b<256;b++) if(!bytes.includes(b)){bytes.push(b);chars.push(256+n++);}
    this.byteMap = Object.fromEntries(bytes.map((b,i)=>[b,String.fromCodePoint(chars[i])]));
    this.charMap = Object.fromEntries(bytes.map((b,i)=>[String.fromCodePoint(chars[i]),b]));
  }
  encode(text) {
    const pieces = text.match(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) || [];
    const ids=[];
    for(const piece of pieces) {
      let word = Array.from(new TextEncoder().encode(piece), b=>this.byteMap[b]);
      while(word.length>1) {
        let best=Infinity, pos=-1;
        for(let i=0;i<word.length-1;i++) {
          const rank=this.ranks.get(word[i]+"\0"+word[i+1]);
          if(rank!==undefined && rank<best){best=rank;pos=i;}
        }
        if(pos<0) break;
        const a=word[pos], b=word[pos+1], merged=[];
        for(let i=0;i<word.length;i++) {
          if(word[i]===a && word[i+1]===b){merged.push(a+b);i++;}
          else merged.push(word[i]);
        }
        word=merged;
      }
      ids.push(...word.map(c=>this.vocab[c] ?? 1));
    }
    return ids;
  }
  decode(ids) {
    const bytes=[];
    for(const id of ids) {
      if(id<4) continue;
      for(const c of this.inverse[id] || "") if(this.charMap[c]!==undefined) bytes.push(this.charMap[c]);
    }
    return new TextDecoder().decode(new Uint8Array(bytes));
  }
}
if(typeof module !== "undefined") module.exports = {StoryTokenizer};
if(typeof document !== "undefined") {
  const $=id=>document.getElementById(id);
  const assetBase=new URL(".",document.currentScript.src);
  async function fetchAsset(path, json=false) {
    const url=new URL(path,assetBase);
    const response=await fetch(url);
    if(!response.ok) throw Error(`Missing asset ${path} (HTTP ${response.status}). Check the Vercel root directory and deployment files.`);
    const bytes=await response.arrayBuffer();
    const start=new TextDecoder().decode(bytes.slice(0,100)).trimStart();
    if(start.startsWith("<") || start.startsWith("The page cannot") || start.startsWith("Not Found"))
      throw Error(`Vercel returned a page instead of ${path}. Redeploy with the public/models folder included.`);
    if(json) {
      try { return JSON.parse(new TextDecoder().decode(bytes)); }
      catch { throw Error(`Invalid JSON in ${path}. Check the deployed file.`); }
    }
    return new Uint8Array(bytes);
  }
  let tokenizer, sessions;
  async function load() {
    if(sessions) return;
    if(typeof ort==="undefined") throw Error("Runtime failed to load. Check your internet connection.");
    ort.env.wasm.wasmPaths="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    ort.env.wasm.numThreads=1;
    const spec=await fetchAsset("models/tokenizer.json",true);
    tokenizer=new StoryTokenizer(spec);
    const loaded={};
    for(const kind of ["attn","ttt"]) {
      $("status").textContent="Loading "+kind+" model…";
      const model=await fetchAsset("models/"+kind+".onnx");
      loaded[kind]=await ort.InferenceSession.create(model,{executionProviders:["wasm"]});
    }
    sessions=loaded;
  }
  function choose(logits,temp) {
    let candidates=Array.from(logits,(v,i)=>[i,v]).filter(([i,v])=>i>=3 && Number.isFinite(v));
    candidates.sort((a,b)=>b[1]-a[1]); candidates=candidates.slice(0,40);
    if(temp===0) return candidates[0][0];
    const weights=candidates.map(([,v])=>Math.exp((v-candidates[0][1])/temp));
    let r=Math.random()*weights.reduce((a,b)=>a+b,0);
    for(let i=0;i<weights.length;i++){r-=weights[i];if(r<=0)return candidates[i][0];}
    return candidates[0][0];
  }
  async function generate(kind,prompt,count,temp) {
    const ids=[2,...tokenizer.encode(prompt)];
    const generated=[];
    for(let step=0;step<count;step++) {
      const prefix=ids.slice(-64), data=new BigInt64Array(64);
      prefix.forEach((v,i)=>data[i]=BigInt(v));
      const out=await sessions[kind].run({
        input_ids:new ort.Tensor("int64",data,[1,64]),
        position:new ort.Tensor("int64",BigInt64Array.of(BigInt(prefix.length-1)),[1])
      });
      const next=choose(out.logits.data,temp);
      if(next===3) break;
      ids.push(next); generated.push(next);
    }
    return tokenizer.decode(generated);
  }
  $("generate").addEventListener("click",async()=>{
    const prompt=$("prompt").value.trim(), count=Number($("count").value), temp=Number($("temp").value);
    if(!prompt || !Number.isInteger(count)||count<1||count>24||!Number.isFinite(temp)||temp<0||temp>2){
      $("status").textContent="Enter a prompt and valid generation settings.";return;
    }
    $("generate").disabled=true;
    try {
      await load();
      if(tokenizer.encode(prompt).length>39) throw Error("Please keep the prompt within 39 tokens.");
      for(const kind of ["attn","ttt"]) {
        $("status").textContent="Generating with "+kind+"…";
        const start=performance.now();
        const result=await generate(kind,prompt,count,temp);
        $(kind).textContent=prompt+result;
        $(kind).title=((performance.now()-start)/1000).toFixed(2)+" seconds";
      }
      $("status").textContent="Generation complete.";
    } catch(e) { $("status").textContent="Error: "+e.message; }
    finally { $("generate").disabled=false; }
  });
}
