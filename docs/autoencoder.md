# The autoencoder

`autoencoder.py` trains an autoencoder on the numbers that `node index.js process` writes, and builds new models from it.

It needs Python 3 with `numpy`, `docopt` and Keras with TensorFlow. The program was last changed in 2019 and has not been
tested with current versions of Keras. It calls `node index.js reconstruct`, so run `npm install` first.

All commands have the following format

	./autoencoder.py <command> <args...>
	
## Training

To train the autoencoder (this will automatically create a new model, or train from an existing model):

	./autoencoder.py train <num-epochs>

Where `<num-epochs>` is the number of epochs that the model will train for. For example, if the model has been trained for 100 epochs, training it for 50 will train it from 100 -> 150 epochs.

### Autosaving

By default, the model is autosaved to `model`, and is autosaved to `<autosave-path>/model.h5` and `<autosave-path>/model_state.json` every `<autosave-frequency>` epochs. It's fine to kill the training process (so long as it isn't in the middle of autosaving), as it will by default just restore from the latest autosave. You can change the autosave directory, and the autosave frequency, with the arguments

	--autosave-path <autosave-path>
	--autosave <autosave-frequency>	
	
By default the path is `model` and the frequency is `10`. The frequency is the frequency that it saves between epochs (10 => will save the model state every 10 epochs).

### Snapshots

The model also saves snapshots every n epochs into a separate directory. By default this is `model/snapshots`, and if you change autosave-path you will need to set this explicitly (and should be set to `<model-path>/snapshots`). You can change this with

	--snapshot <snapshot_frequency>
	--snapshot-path <snapshot_path>


### Loading from another model directory

To load from a specific model, use

	--model <model_path>
	
Note that this only specifies that you want to *load* from that path and will need to set autosave-path and snapshot-path if you want to write back to it. Mostly, this is useful to resume training from snapshots, i.e. `--model model/snapshots/20`, and can be used for most other commands.

### Other options

**Only load datasets you trust.** The dataset is a Python pickle, and loading a pickle can run any code it contains.

You can set the dataset source (expects a URL) with

	--use-dataset <dataset-path>
	
By default, this is https://raw.githubusercontent.com/SeijiEmery/shape-net-data/master/datasets/training-lv5.pkl, and should be a pickled dictionary with two entries: `data`, a 2d numpy array of `samples (from obj files)` x `data (see our parameterization)`, and `keys`, a list of the source files corresponding to data. `len(keys)` should match `# samples`, i.e. `data.shape[0]`. The program checks another dataset for all of this and prints an error message if something is wrong.

Lastly, you can set the train / test split with

	--train-test-split <split_ratio>
	
This is expected to be a value on (0, 1), with eg. 0.8 => 80% train, 20% test.

## Summarize (get logs)

	./autoencoder.py summarize-runs <model-path>
	
This will summarize each snapshot in `<model-path>/snapshots`, and build a combined .csv summary in `summary/<model-path-name>.csv`. This gives you a lot of data, including distribution info (mean, min, max, variance) for all inputs / outputs. You can visualize this with `visualize_summaries.ipynb`.

Summary data for each epoch is built and cached into model directories as `<model-path>/snapshots/**/model_summary.json`. When this is present, it's read, and when not present, the respective `model.h5` file is loaded and a summary is generated from that, then saved. While snapshots are only saved every `<snapshot_frequency>` epochs, snapshot summaries are saved (to snapshot directories) whenever the model autosaves. For details, see `AutoencoderModel.train()`. In short, summary datapoints are limited by the autosave frequency, and thus if you want datapoints every epoch you must set this to 1. This makes training slower.

You can find a sample summary at <https://github.com/SeijiEmery/shape-net-data/tree/master/archived_models/mse-relu-epoch-633-summary>

## Evaluating the model

### Repredict (i.e. use the trained autoencoder to reproduce N test + N train obj meshes)

	./autoencoder.py repredict <output-directory> <num-output-train-and-test-meshes> [--model <path-to-model-snapshot>]

You can also run

	./autoencoder.py repredict snapshot <epoch> <num-outputs>
	
Which is equivalent to

	./autoencoder.py repredict repredicted <num-outputs> --model model/snapshots/<epoch>
	
Note that this command (and all of the following commands) internally runs `node index.js reconstruct <data-path> <output-mesh-path>` many times to actually reconstruct the obj models. If you get errors, run `npm install` first.
	
### Gen-random (i.e. use the trained decoder to build N random models by sampling randomly from the encoder's latent space)

	./autoencoder.py gen-random <output-directory> <num-outputs> [--model <path-to-model-snapshot>]
	
### Generate mesh representations of encoding values / latent space
	
	./autoencoder.py gen-latent-models <output> [--model <path-to-model-snapshot>]
	
### Linearly combine existing models

	./autoencoder.py interpolate <key1 (from)> <key2 (to)> <interp>
	./autoencoder.py add-features <key1 (add features to)> <key2 (add features from)>
	./autoencoder.py remix <key1 (original)> <key2 (add features)> <key3 (subtract features)>
	
Keys correspond to model names in the source dataset. You can list all of them with

	./autoencoder.py list-keys
	
All of these will do some variation of 'add / subtract features of rebuilt obj models through autoencoder latent space'. Interpolate will morph from one model to another. `<interp>` specifies the step size, i.e. 0.1 will step from 0.0, 0.1, 0.2, ..., 0.9, 1.0, and generate obj meshes for each of those. This works as well as `repredict` does for the models you're passing in.

`add-features` will implicitly do that (using 0.1 interp steps), but instead of interpolating will add one model's features to another. This was experimental and does not work for the model we've trained (i.e. does not produce recognizable car models).

`remix` will do the same, but adding one model's features and subtracting another's. This was an improvement on `add-features`, and works to a degree.

### Data repository

You can find samples of all of the above at <https://github.com/SeijiEmery/shape-net-data/tree/master/archived_models>. For example, you can download a trained model from there and evaluate and run the above commands on it.
