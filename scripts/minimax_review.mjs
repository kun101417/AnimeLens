// Model calls go through the user's already authenticated WorkBuddy broker.
// This script never reads/exports an account token and never sets a fallback model.
import fs from 'node:fs/promises';
import path from 'node:path';
import {connectWorkBuddy} from './workbuddy_ipc.mjs';

const [mode='handshake',input,output]=process.argv.slice(2);
const client=await connectWorkBuddy();
try {
  const {channel}=await client.call('broker/GetPipe',{pipe:'wb.request'});
  const prompt=mode==='handshake'?'This is the user-authorized AnimeLens coding collaboration handshake. Reply exactly HANDSHAKE_ANIMELENS_OK. No tools or file access.':await fs.readFile(input,'utf8');
  const body={model:'minimax-m4',stream:true,reasoning_effort:'low',max_tokens:mode==='handshake'?1024:8192,
    messages:[{role:'user',content:prompt}]};
  const response=await client.call(channel+'/http.fetch',{
    method:'POST',path:'/v2/chat/completions',headers:{'content-type':'application/json','accept':'application/json'},
    body_b64:Buffer.from(JSON.stringify(body)).toString('base64')},'call');
  const text=Buffer.from(response.body_b64||'','base64').toString('utf8');
  let result;try{result=JSON.parse(text);}catch{
    let content='',model,usage,finish;
    for(const line of text.split(/\r?\n/)) {
      if(!line.startsWith('data:'))continue;
      const raw=line.slice(5).trim();if(!raw||raw==='[DONE]')continue;
      let chunk;try{chunk=JSON.parse(raw);}catch{continue;}
      if(chunk.error)throw new Error('WorkBuddy streamed model error: '+JSON.stringify(chunk.error));
      model=chunk.model||model;usage=chunk.usage||usage;
      for(const choice of chunk.choices||[]) {
        content+=choice.delta?.content||choice.message?.content||'';
        finish=choice.finish_reason||finish;
      }
    }
    result={model,usage,choices:[{message:{content},finish_reason:finish}]};
  }
  const folder=path.resolve('data/collaboration');await fs.mkdir(folder,{recursive:true});
  await fs.writeFile(path.join(folder,mode+'.response.json'),JSON.stringify({status:response.status,result},null,2));
  if(response.status!==200)throw new Error(`WorkBuddy model request returned HTTP ${response.status}: ${JSON.stringify(result.error||result.message||result).slice(0,600)}`);
  const model=result.model||result.data?.model;
  if(!model||!String(model).toLowerCase().includes('minimax-m4'))throw new Error('Response did not attest the requested MiniMax-M4 model; review not accepted');
  const content=result.choices?.[0]?.message?.content??result.data?.choices?.[0]?.message?.content;
  if(!content)throw new Error('MiniMax-M4 returned no final response content');
  if(output)await fs.writeFile(output,content,'utf8');
  console.log(JSON.stringify({connected:true,model,status:response.status,usage:result.usage||null,content}));
} finally {client.close();}
