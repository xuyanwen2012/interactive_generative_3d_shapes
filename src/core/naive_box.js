'use strict';

const THREE = require('three');

/**
 * A box whose vertices and faces are subdivided in place. It replaces
 * THREE.Geometry, which three.js removed in r125.
 */
class NaiveBox {

  /**
   * @param cornerPoints {Array.<Vector3>} Must contain 8 Vector3 describing
   * the corresponding corner points.
   */
  constructor(cornerPoints) {
    this.vertices = cornerPoints.slice(0);

    /**
     * @type {Array.<{a: number, b: number, c: number}>}
     */
    this.faces = [];

    /**
     *      Note the index here should match the .vertices
     *
     *      @type {Array.<Vector3>}
     */
    this.vertexNormals = [
      new THREE.Vector3(-1, -1, -1),
      new THREE.Vector3(1, -1, -1),
      new THREE.Vector3(-1, 1, -1),
      new THREE.Vector3(1, 1, -1),
      new THREE.Vector3(-1, -1, 1),
      new THREE.Vector3(1, -1, 1),
      new THREE.Vector3(-1, 1, 1),
      new THREE.Vector3(1, 1, 1),
    ];

    this.vertexNormals.forEach(v => v.normalize());

    /*
        7____6      y
      3/___2/|    x | z
      | 5__|_4     \|/
      1/___0/
    */
    this.faces.push({a: 1, b: 0, c: 2});
    this.faces.push({a: 3, b: 1, c: 2});
    this.faces.push({a: 0, b: 4, c: 6});
    this.faces.push({a: 2, b: 0, c: 6});
    this.faces.push({a: 4, b: 5, c: 7});
    this.faces.push({a: 6, b: 4, c: 7});
    this.faces.push({a: 5, b: 1, c: 3});
    this.faces.push({a: 7, b: 5, c: 3});
    this.faces.push({a: 3, b: 2, c: 6});
    this.faces.push({a: 7, b: 3, c: 6});
    this.faces.push({a: 5, b: 4, c: 0});
    this.faces.push({a: 1, b: 5, c: 0});
  }

  /**
   * @return {BufferGeometry} non-indexed, with smooth vertex normals
   */
  toBufferGeometry() {
    const index = [];
    this.faces.forEach(face => index.push(face.a, face.b, face.c));

    const indexed = new THREE.BufferGeometry().setFromPoints(this.vertices);
    indexed.setIndex(index);
    indexed.computeVertexNormals();
    return indexed.toNonIndexed();
  }
}

module.exports = NaiveBox;
