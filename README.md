# Interactive Generative 3D Shapes

Turns 3D models into short lists of numbers with a shrink-wrap algorithm, and trains an autoencoder on them to make new shapes.
The shrink-wrap part is JavaScript with [three.js](https://threejs.org/), the autoencoder is Python with Keras.

![A car-like mesh of 30,912 triangles, and the shapes rebuilt from its parameters after 0, 1, 2, 3 and 5 levels](docs/images/shrinkwrap.png)

*Output of `process` and `reconstruct` for a simple test mesh. Level 5 describes the shape with 6,162 numbers.*

This is an unofficial reproduction, by Yanwen (Ivan) Xu and [Seiji Emery](https://github.com/SeijiEmery), of this paper:

> Nobuyuki Umetani. 2017. **Exploring Generative 3D Shapes Using Autoencoder Networks**. In *SIGGRAPH Asia 2017 Technical Briefs*. [[DOI]](https://doi.org/10.1145/3145749.3145758) [[Autodesk Research page]](https://www.research.autodesk.com/publications/exploring-generative-3d-shapes-using-autoencoder-networks/)

The method is the paper author's work. This code is not affiliated with or endorsed by Autodesk.

## How it works

1. **Shrink-wrap.** Start from 8 corner points around the model. At each level, split every edge in the middle and move the new
   point along its normal until it hits the model. Only the distance is stored.
2. **Same length for every model.** All models at one level give a list of the same length, whatever their original mesh was.
3. **Autoencoder.** Train on those lists. Points in its latent space decode to new lists, and `reconstruct` turns a list back
   into a mesh.

## Install

Requires Node.js 22.18 or newer.

```sh
npm install
```

## Turn models into parameters, and back

The output directories must exist first.

```sh
mkdir -p params rebuilt
node index.js process <directory-with-obj-files> params     # .obj  -> .json
node index.js reconstruct params rebuilt                    # .json -> .gen.obj
```

**The first 8 lines of each `.obj` file must be its 8 corner points**, as `v x y z` lines with decimals. They have to lie on the
model, in this order, where − and + are the low and the high side of x, y and z:

`−−−`, `+−−`, `−+−`, `++−`, `−−+`, `+−+`, `−++`, `+++`

The program does not compute them. Without them it still runs, but the result is not the model.

| Option | Meaning |
|---|---|
| `--levels <N>` | Number of levels, 5 by default. Use the same number for `process` and `reconstruct` |
| `--limit <N>` | Only handle N files |
| `--rebuild` | Also redo files that are already in the output directory |

`--workers` does not work at the moment. `node index.js process --help` lists everything.

## Viewer

```sh
npm start
```

This starts the webpack development server. The viewer loads `models/1b94aad142e6c2b8af9f38a1ee687286.obj`, which is not in this
repository, so put a model there first.

![The viewer showing a shrink-wrapped car](docs/images/viewer.gif)

## Autoencoder

```sh
./autoencoder.py train <num-epochs>
./autoencoder.py gen-random <output-directory> <num-outputs>
```

[docs/autoencoder.md](docs/autoencoder.md) describes the Python packages, training, snapshots and the other commands. The default
dataset and trained models are in [shape-net-data](https://github.com/SeijiEmery/shape-net-data).

**Only load datasets you trust.** The dataset is a Python pickle, and loading a pickle can run any code it contains.

## References

- Nobuyuki Umetani, [Exploring Generative 3D Shapes Using Autoencoder Networks](https://www.research.autodesk.com/publications/exploring-generative-3d-shapes-using-autoencoder-networks/), 2017
- [ShapeNet](https://www.shapenet.org/), the collection that the car models come from

## Licence

This repository has no licence. The code is published to be read; ask before you reuse it.
