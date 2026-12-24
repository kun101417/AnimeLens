// Authenticated local IPC client using WorkBuddy's installed broker protocol.
// Credentials stay in memory and are never copied to project files or printed.
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';

export async function connectWorkBuddy() {
  const configDir=process.env.WORKBUDDY_CONFIG_DIR||path.join(os.homedir(),'.workbuddy');
  const {endpoint,ticket}=JSON.parse(await fs.readFile(path.join(configDir,'wbipc','endpoint.json'),'utf8'));
  if(typeof endpoint!=='string'||typeof ticket!=='string')throw new Error('Invalid WorkBuddy IPC discovery record');
  const socket=net.createConnection(endpoint);socket.setTimeout(120000);
  socket.setEncoding('utf8');
  let buffer='',nextId=0,readyResolve,readyReject;
  const pending=new Map();
  const ready=new Promise((resolve,reject)=>{readyResolve=resolve;readyReject=reject;});
  const clientNonce=crypto.randomBytes(16).toString('base64url');
  function proof(role,serverNonce) {
    const chunks=[];
    for(const text of [role==='server'?'wbipc-s':'wbipc-c','1',endpoint,clientNonce,serverNonce]) {
      const b=Buffer.from(text,'utf8'),length=Buffer.alloc(4);length.writeUInt32BE(b.length);chunks.push(length,b);
    }
    return crypto.createHmac('sha256',ticket).update(Buffer.concat(chunks)).digest('base64url');
  }
  const send=frame=>socket.write(JSON.stringify(frame)+'\n');
  socket.on('connect',()=>send({type:'session_hello',protocol_min:1,protocol_max:1,client_nonce:clientNonce,
    ticket_id:crypto.createHash('sha256').update(ticket,'utf8').digest('hex').slice(0,16),
    client:{kind:'cli',id:'animelens-codex',version:'0.1'}}));
  socket.on('data',data=>{
    buffer+=data.toString('utf8');
    while(buffer.includes('\n')) {
      const i=buffer.indexOf('\n'),line=buffer.slice(0,i);buffer=buffer.slice(i+1);if(!line)continue;
      try {
        const frame=JSON.parse(line);
        if(frame.type==='session_challenge') {
          const expected=Buffer.from(proof('server',frame.server_nonce)),actual=Buffer.from(frame.server_proof||'');
          if(expected.length!==actual.length||!crypto.timingSafeEqual(expected,actual))throw new Error('WorkBuddy broker proof verification failed');
          send({type:'session_prove',client_proof:proof('client',frame.server_nonce)});
        } else if(frame.type==='session_hello_ack')readyResolve(frame);
        else if(frame.type==='session_hello_error')readyReject(new Error('WorkBuddy handshake: '+frame.code));
        else if(frame.id!==undefined&&pending.has(frame.id)) {
          const {resolve,reject}=pending.get(frame.id);pending.delete(frame.id);
          frame.error?reject(new Error(frame.error.code+': '+frame.error.message)):resolve(frame.result);
        }
      }catch(e){readyReject(e);socket.destroy(e);}
    }
  });
  socket.on('error',e=>{readyReject(e);for(const p of pending.values())p.reject(e);pending.clear();});
  socket.on('close',()=>{const e=new Error('WorkBuddy IPC connection closed');readyReject(e);for(const p of pending.values())p.reject(e);pending.clear();});
  socket.on('timeout',()=>socket.destroy(new Error('WorkBuddy IPC timed out')));
  const handshake=await ready;
  return {handshake,close:()=>socket.end(),
    call(method,params={},mode){return new Promise((resolve,reject)=>{const id=++nextId;pending.set(id,{resolve,reject});send({jsonrpc:'2.0',id,method,params,...mode?{mode}:{}});});}
  };
}

if(process.argv[1]&&path.resolve(process.argv[1])===path.resolve(fileURLToPath(import.meta.url))) {
  const client=await connectWorkBuddy();
  console.log(JSON.stringify({connected:true,protocol:client.handshake.protocol,pipes:client.handshake.pipes}));
  for(const pipe of client.handshake.pipes) {
    const result=await client.call('broker/GetPipe',{pipe});
    console.log(JSON.stringify({pipe,channel:result.channel,methods:result.methods}));
  }
  client.close();
}
