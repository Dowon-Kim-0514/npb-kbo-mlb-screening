import fs from 'node:fs';fs.writeFileSync(process.argv[3],JSON.stringify(JSON.parse(fs.readFileSync(process.argv[2],'utf8'))));
