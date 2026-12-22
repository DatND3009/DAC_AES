import fs from 'node:fs/promises';
import {FileBlob, SpreadsheetFile, Workbook} from '@oai/artifact-tool';

const original = await SpreadsheetFile.importXlsx(await FileBlob.load('DAC_AES Exps.xlsx'));
const before = await original.render({sheetName:'Sheet1', range:'B2:N14', scale:1, format:'png'});
await fs.writeFile('tmp/custom_v1/baseline_preview.png', new Uint8Array(await before.arrayBuffer()));
console.log('Rendered existing baseline sheet');
// Write the additional tab separately so package assembly can preserve the original tab byte-for-byte.
const workbook = Workbook.create();
const sheet = workbook.worksheets.add('Maze custom v1');
sheet.showGridLines = false;
const manifest = JSON.parse(await fs.readFile('experiments/maze_custom_v1.json','utf8'));
sheet.getRange('B2:K61').format.font = {name:'Arial',size:10};
sheet.getRange('B2:K61').format.verticalAlignment = 'center';
sheet.getRange('B2:K2').merge();
sheet.getRange('B2').values = [['Maze custom v1: 54 runs, 150k steps, 6 paired seeds']];
sheet.getRange('B2:K2').format.fill = '#00FFFF';
sheet.getRange('B2:K2').format.font = {name:'Arial',size:14,bold:true};
sheet.getRange('B2:K2').format.rowHeight = 25;
sheet.getRange('B3').values = [['Maze custom v1']];
sheet.getRange('B5:K5').merge();
sheet.getRange('B5').values = [['+1 on target entry; re-entry allowed; 1000-step episodes. Door A-B-A at 50k/100k.']];
sheet.getRange('B7:K7').values = [['run_id','model','mode','seed','session','steps','target_mode','door_drift','alpha','beta']];
sheet.getRange('B7:K7').format.fill = '#FFFF00';
sheet.getRange('B7:K7').format.font = {name:'Arial',size:10,bold:true};
sheet.getRange('B7:K7').format.horizontalAlignment = 'center';
sheet.getRange('B8:K61').values = manifest.runs.map(r => [r.run_id,r.model,r.mode,r.seed,r.session,r.steps,r.target_mode,Number(r.door_drift),r.alpha,r.beta]);
sheet.getRange('B7:K61').format.rowHeight = 14;
sheet.getRange('E8:G61').format.horizontalAlignment = 'right';
sheet.getRange('J8:K61').format.horizontalAlignment = 'right';
sheet.getRange('H8:I61').format.horizontalAlignment = 'center';
sheet.getRange('G8:G61').setNumberFormat('#,##0');
sheet.getRange('A:A').format.columnWidth = 2;
for (const [column,width] of [['B',14],['C',26],['D',21],['E',9],['F',10],['G',13],['H',17],['I',14],['J',9],['K',10]])
  sheet.getRange(`${column}:${column}`).format.columnWidth = width;
for (let session=0;session<9;session++) {
  const first=8+6*session;
  if(session%2===1) sheet.getRange(`B${first}:K${first+5}`).format.fill='#EFF6FA';
}
sheet.freezePanes.freezeRows(7);
sheet.freezePanes.freezeColumns(4);
workbook.recalculate();
const preview = await workbook.render({sheetName:sheet.name,range:'B2:K25',scale:1.4,format:'png'});
await fs.writeFile('tmp/custom_v1/new_tab_preview.png',new Uint8Array(await preview.arrayBuffer()));
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save('tmp/custom_v1/new_tab.xlsx');
console.log('Authored and rendered new tab with 54 runs');
