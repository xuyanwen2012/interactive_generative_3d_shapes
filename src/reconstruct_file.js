'use strict';

const fs = require('fs');
const path = require('path');
const Reconstructor = require('./core/reconstructor');
const writeObj = require('./core/obj_writer');

function reconstruct (args) {
    // console.dir(args);
    console.log(`loading ${args.input}`);
    const data = JSON.parse(fs.readFileSync(args.input));
  
  console.log(`reconstructing with ${args.levels} subdivision levels`);
  const reconstructor = new Reconstructor(data);
  reconstructor.modify(args.levels);

  const result = writeObj(reconstructor.geometry.toBufferGeometry());

  console.log(`saving as ${args.output}`);
    fs.writeFileSync(args.output, result, 'utf8');
    // fs.writeFile(args.output, result, 'utf8', (err) => {
    //     if (err) throw err;
    //     console.log('done');
    // });
}

module.exports = reconstruct;
