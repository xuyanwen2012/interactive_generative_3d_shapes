'use strict';

/**
 * @param geometry {BufferGeometry} non-indexed, with positions and normals
 * @return {string} The content of the obj file as string.
 */
function writeObj(geometry) {
  const {position, normal} = geometry.attributes;
  const lines = ['o '];

  for (let i = 0; i < position.count; i++) {
    lines.push(`v ${position.getX(i)} ${position.getY(i)} ${position.getZ(i)}`);
  }
  for (let i = 0; i < normal.count; i++) {
    lines.push(`vn ${normal.getX(i)} ${normal.getY(i)} ${normal.getZ(i)}`);
  }
  for (let i = 1; i <= position.count; i += 3) {
    lines.push(`f ${i}//${i} ${i + 1}//${i + 1} ${i + 2}//${i + 2}`);
  }

  return lines.join('\n') + '\n';
}

module.exports = writeObj;
