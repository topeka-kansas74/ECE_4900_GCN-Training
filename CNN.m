clear;
clc;
rng default

dataFolder = "/home/kronos/Downloads/GCN_coding/ML_data/ML_data";
inputSize = [128 128];

% Read PNGs from class folders; folder names become labels
imds = imageDatastore(dataFolder, ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames", ...
    FileExtensions=".png");

files = string(imds.Files);
Y = imds.Labels;

fprintf("Images found: %d\n", numel(files));
disp(countcats(Y))
disp(categories(Y))

% Load, resize, and prepare images for the CNN
X = zeros(inputSize(1), inputSize(2), 1, numel(files), "single");

for k = 1:numel(files)
    A = imread(char(imds.Files{k}));

    % Convert color PNGs to grayscale; leave grayscale images as-is
    if ndims(A) == 3
        A = rgb2gray(A);
    end

    A = imresize(A, inputSize);
    A = single(A);

    % Scale typical 8-bit PNG values to [0, 1]
    if max(A(:)) > 1
        A = A / 255;
    end

    X(:,:,1,k) = A;
end


% Random train/validation/test split
n = numel(Y);
p = randperm(n);

nTrain = floor(0.80*n);
nVal   = floor(0.20*n);

idxTrain = p(1:nTrain);
idxVal   = p(nTrain+1:nTrain+nVal);
idxTest  = p(nTrain+nVal+1:end);

% Small basic CNN
layers = [
    imageInputLayer([inputSize 1], Normalization="zscore")

    convolution2dLayer(3, 16, Padding="same")
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, Stride=2)

    convolution2dLayer(3, 32, Padding="same")
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, Stride=2)

    fullyConnectedLayer(64)
    reluLayer
    dropoutLayer(0.3)

    fullyConnectedLayer(4)
    softmaxLayer
    classificationLayer
];

options = trainingOptions("adam", ...
    MaxEpochs=20, ...
    MiniBatchSize=32, ...
    Shuffle="every-epoch", ...
    ValidationData={X(:,:,:,idxVal), Y(idxVal)}, ...
    Plots="training-progress", ...
    Verbose=false);

net = trainNetwork(X(:,:,:,idxTrain), Y(idxTrain), layers, options);

% Evaluate on held-out test samples
YPred = classify(net, X(:,:,:,idxTest));
accuracy = mean(YPred == Y(idxTest));
fprintf("Test accuracy: %.1f%%\n", 100*accuracy);

figure
confusionchart(Y(idxTest), YPred)
title("Test-set confusion matrix")

save("ook_cnn.mat", "net", "inputSize");

