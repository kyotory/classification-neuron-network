# Shape Classification Neural Network

A small educational neural network written in C. The program learns to classify binary images of three geometric shapes: circles, squares, and triangles.

## Overview

The project implements a fully connected feed-forward neural network without relying on a machine-learning framework. It includes both training and inference modes.

The main implementation features are:

- sigmoid activation functions;
- training with backpropagation;
- configurable input size, number of hidden layers, hidden-layer width, output count, and learning rate;
- text-based model serialization and loading;
- batch processing of sample files from a directory;
- classification output for the three shape classes;
- evaluation with a confusion matrix, accuracy, macro-precision, macro-recall, and macro-F1;
- reporting of training time and estimated network memory usage.

For the supplied three-class task, the output indices are interpreted as follows:

| Output index | Class |
|---:|---|
| 0 | Circle |
| 1 | Square |
| 2 | Triangle |

## Technology

- C (C99)
- CMake 3.10 or newer
- Standard C library and the platform math library (`libm`)

The sample collector uses the POSIX directory API (`dirent.h`), so build in a POSIX-compatible environment such as Linux or macOS, or use a Windows toolchain that provides that API.

## Project layout

```text
.
├── data/       # Training and test samples, and the saved model
├── include/    # Public declarations
├── scripts/    # Project scripts
├── src/        # Neural network and command-line implementation
└── CMakeLists.txt
```

## Build

Run these commands from the repository root:

```bash
cmake -S . -B build
cmake --build build
```

The executable is created as `build/neural_net`.

## Dataset format

The training and test directories contain one text file per image sample. Each file has:

1. A first line containing the target class vector. The loader extracts exactly the required number of `0` and `1` characters from this line.
2. The remaining lines containing the image pixels, also encoded with `0` and `1` characters. The loader reads exactly the configured number of input values.

For a three-output network, the target vector is one-hot encoded. For example, `100` represents output class 0, `010` class 1, and `001` class 2. A 7×7 binary image contains 49 pixel values, so the input size for that dataset is `49`.

The order of the pixel values must be consistent across all samples. The loader ignores characters other than `0` and `1`, which allows whitespace or line breaks to be used for readability.

## Usage

The command-line interface supports two modes:

```text
neural_net train <folder> <inputs> <hidden_layers> <neurons> <outputs> <learning_rate>
neural_net predict <model> <folder>
```

### Train a model

The following example uses 49 inputs, three hidden layers with 10 neurons each, three output classes, and a learning rate of 0.1:

```bash
cd build
./neural_net train ../data/train 49 3 10 3 0.1
```

Training processes the samples repeatedly for up to 10,000 epochs and stops early when the average error reaches the configured threshold. The trained model is written to `../data/model` relative to the process working directory.

### Run inference

After training, evaluate the saved model against the test samples:

```bash
./neural_net predict ../data/model ../data/test
```

For each sample, the program prints the actual and predicted class, normalized output scores, and aggregate evaluation metrics.

> **Working-directory note:** The model output path is relative (`../data/model`). The example commands deliberately run the executable from the `build/` directory so that the paths match the source code's defaults.

## Implementation notes

The network topology is configured at runtime. The input layer size is supplied as the `inputs` argument, each hidden layer has the same width specified by `neurons`, and the final layer uses the requested number of outputs. Training updates the network weights sample by sample.

The reported class percentages are obtained by normalizing the output activations by their sum. They are useful as relative class scores, but they are not produced by a softmax layer and should not automatically be interpreted as calibrated probabilities.

## Limitations

- The example task is fixed to three shape labels in the reporting code; changing the output count alone does not make the display and metrics fully generic.
- The input data is binary and must use the same dimensions and pixel ordering as the model configuration.
- The project is intended as a learning example rather than a production-grade machine-learning package.

