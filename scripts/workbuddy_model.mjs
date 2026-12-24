// Explicit, bounded model collaboration through the authenticated desktop broker.
// Account tokens remain in WorkBuddy. Reasoning content is neither saved nor shown.
import fs from 'node:fs/promises';
import path from 'node:path';
import {connectWorkBuddy} from './workbuddy_ipc.mjs';

const [model,input,output,limit='1536']=process.argv.slice(2);
if(!['glm-5.4','minimax-m4'].includes(model)||!input||!output)
  throw new Error('Usage: node scripts/workbuddy_model.mjs glm-5.4 request.txt reply.md [token_limit]');
const tokenLimit=Number(limit);
if(!Number.isInteger(tokenLimit)||tokenLimit<32||tokenLimit>3072)throw new Error('token_limit must be 32..3072');
const client=await connectWorkBuddy();
try {
  const {channel}=await client.call('broker/GetPipe',{pipe:'wb.request'});
  const prompt=await fs.readFile(input,'utf8');
  // WorkBuddy requires streaming, but buffers SSE into a 640 KiB inline reply.
  // Keep tasks small; larger code deliveries must be split into separate calls.
  const body={model,stream:true,reasoning_effort:'low',max_tokens:tokenLimit,messages:[{role:'user',content:prompt}]};
  const response=await client.call(channel+'/http.fetch',{
    method:'POST',path:'/v2/chat/completions',headers:{'content-type':'application/json','accept':'application/json'},
    body_b64:Buffer.from(JSON.stringify(body)).toString('base64')},'call');
  const raw=Buffer.from(response.body_b64||'','base64').toString('utf8');
  let result;
  try {result=JSON.parse(raw);} catch {
    let content='',attested,usage,finish;
    for(const line of raw.split(/\r?\n/)) {
      if(!line.startsWith('data:'))continue;
      const value=line.slice(5).trim();if(!value||value==='[DONE]')continue;
      let chunk;try{chunk=JSON.parse(value);}catch{continue;}
      if(chunk.error)throw new Error('Model request failed: '+JSON.stringify(chunk.error).slice(0,300));
      attested=chunk.model||attested;usage=chunk.usage||usage;
      for(const choice of chunk.choices||[]) {
        content+=choice.delta?.content||choice.message?.content||'';
        finish=choice.finish_reason||finish;
      }
    }
    result={model:attested,usage,choices:[{message:{content},finish_reason:finish}]};
  }
  if(response.status!==200)throw new Error('WorkBuddy returned HTTP '+response.status);
  const attested=result.model||result.data?.model;
  if(String(attested).toLowerCase()!==model.toLowerCase())throw new Error('Requested model was not attested');
  const choice=result.choices?.[0]||result.data?.choices?.[0];
  if(!choice?.message?.content||choice.finish_reason==='length')throw new Error('No complete final response; finish_reason='+String(choice?.finish_reason)+'; content_chars='+String(choice?.message?.content?.length||0)+'; not retrying automatically');
  await fs.mkdir(path.dirname(path.resolve(output)),{recursive:true});
  await fs.writeFile(output,choice.message.content,'utf8');
  await fs.writeFile(output+'.receipt.json',JSON.stringify({model:attested,status:response.status,usage:result.usage||null,finish_reason:choice.finish_reason},null,2));
  console.log(JSON.stringify({model:attested,status:response.status,output,usage:result.usage||null}));
} finally {client.close();}
