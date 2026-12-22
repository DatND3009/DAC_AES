import fs from 'node:fs/promises';
import {FileBlob, SpreadsheetFile} from '@oai/artifact-tool';
let workbook;
try { workbook = await SpreadsheetFile.importXlsx(await FileBlob.load('DAC_AES Exps.xlsx')); }
catch(error) {console.error(String(error.message).slice(0,2500)); process.exit(1);}
const image = await workbook.render({sheetName:'Maze custom v1',range:'B2:K25',scale:1.3,format:'png'});
await fs.writeFile('tmp/custom_v1/saved_sheet_preview.png',new Uint8Array(await image.arrayBuffer()));
console.log('Rendered final saved workbook');
