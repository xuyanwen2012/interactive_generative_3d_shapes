const path = require('path');
const {Compilation, sources} = require('webpack');

const html = `<!DOCTYPE html>
<html>
  <head>
    <meta charset="utf-8">
    <title>Interactive Generative 3D Shapes</title>
  </head>
  <body>
    <script src="main.js"></script>
  </body>
</html>
`;

// The page is a single script tag, so it is emitted here instead of through
// html-webpack-plugin, which brings in vulnerable packages.
class EmitHtmlPlugin {
  apply(compiler) {
    compiler.hooks.thisCompilation.tap('EmitHtmlPlugin', (compilation) => {
      compilation.hooks.processAssets.tap({
        name: 'EmitHtmlPlugin',
        stage: Compilation.PROCESS_ASSETS_STAGE_ADDITIONAL
      }, () => compilation.emitAsset('index.html', new sources.RawSource(html)));
    });
  }
}

module.exports = {
  entry: ['./src/client/entry.js'],
  output: {
    path: path.join(__dirname, 'build'),
    filename: 'main.js',
    clean: true
  },
  target: 'web',
  devtool: 'source-map',
  devServer: {
    // Serve the OBJ files that the viewer loads, and nothing else in the repo.
    static: {
      directory: path.join(__dirname, 'models'),
      publicPath: '/models'
    }
  },
  plugins: [
    new EmitHtmlPlugin()
  ]
};
