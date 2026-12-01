import fs from 'node:fs';import path from 'node:path';
const files=['index.html','style.css','board.js','board.json','archive.json','methodology.txt'].sort();
if(JSON.stringify(fs.readdirSync('release-static').sort())!==JSON.stringify(files))throw Error('Unexpected release input');
fs.mkdirSync('dist',{recursive:true});
for(const name of files)fs.copyFileSync(path.join('release-static',name),path.join('dist',name));
if(JSON.stringify(fs.readdirSync('dist').sort())!==JSON.stringify(files))throw Error('Unexpected output file');
