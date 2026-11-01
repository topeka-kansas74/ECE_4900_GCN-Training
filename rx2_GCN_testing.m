%% GCN Evaluation on Non-Ideal Dataset
% This script loads trained GCN weights and a training feature reference 
% from the ideal dataset, extracts features from a non-ideal dataset folder, 
% builds the test-to-training graph connections, and computes the accuracy.

clear;
clc;
close all;

%% 1. Load Trained Weights and Reference Training Data
% Ensure you have saved W1, W2, and Xtrain from your ideal training session.
% Example: save('gcn_trained_model.mat', 'W1', 'W2', 'Xtrain', 'mu', 'sigma');

modelFile = 'gcn_trained_model.mat'; % Update with your saved model path
if ~exist(modelFile, 'file')
    error('Trained model file not found. Please save W1, W2, Xtrain, mu, and sigma from your ideal training run.');
end

load(modelFile, 'W1', 'W2', 'Xtrain', 'mu', 'sigma');

%% 2. Load Non-Ideal Dataset
% Point this path to your folder containing the non-ideal images 
% (organized in subfolders named 0, 1, 2, 3).

nonIdealFolder = "/Users/berilural/Downloads/ML_data/rx_data2"; % Update path as needed

imdsTest = imageDatastore(nonIdealFolder, ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames");

disp('Counts per class in non-ideal dataset:');
disp(countEachLabel(imdsTest));

NTest = numel(imdsTest.Files);
yTest = str2double(string(imdsTest.Labels));

assert(NTest > 0, 'No images found in the non-ideal data folder.');
assert(all(ismember(yTest, 0:3)), 'Expected folder labels to be 0, 1, 2, and 3.');

%% 3. Extract and Standardize Features for Non-Ideal Data
% Use the exact same preprocessing pipeline (grayscale conversion, 
% 24x24 resize) and standardize using the ideal dataset's mu and sigma.

imageSize = 24;
numFeatures = imageSize^2;
Xtest = zeros(NTest, numFeatures);

fprintf('Extracting features from non-ideal dataset...\n');
for i = 1:NTest
    I = imread(imdsTest.Files{i});

    if isinteger(I)
        I = double(I) / double(intmax(class(I)));
    else
        I = double(I);
    end

    if ndims(I) == 3
        I = 0.2989*I(:,:,1) + 0.5870*I(:,:,2) + 0.1140*I(:,:,3);
    end

    I = imresize(I, [imageSize imageSize]);
    Xtest(i,:) = I(:)';
end

% Standardize using the ideal training set's mean (mu) and std (sigma)
Xtest = (Xtest - mu) ./ sigma;

%% 4. Construct Graph Connections (Test-to-Training Adjacency)
% Connect each non-ideal test image to its k most similar training nodes 
% from the ideal dataset using cosine similarity.

k = 8;
nTrain = size(Xtrain, 1);

% Normalize ideal training features
trainNorm = sqrt(sum(Xtrain.^2, 2));
trainNorm(trainNorm < 1e-12) = 1;
XtrainNorm = Xtrain ./ trainNorm;

% Normalize non-ideal test features
testNorm = max(sqrt(sum(Xtest.^2, 2)), 1e-12);
XtestNorm = Xtest ./ testNorm;

% Compute cosine similarity between test nodes and training nodes
Stest = XtestNorm * XtrainNorm';

Atest = sparse(NTest, nTrain);
for i = 1:NTest
    [~, idx] = sort(Stest(i, :), 'descend');
    neighbors = idx(1:min(k, nTrain));
    Atest(i, neighbors) = 1;
end

% Compute degree normalization
% Note: Requires Atrain degree or computing degrees based on training set
trainDegree = sum(sparse(nTrain, nTrain), 2); % Placeholder or load from training if available
% Alternatively, normalize using test and training degrees:
testDegree = full(sum(Atest, 2));

% Simplified degree normalization for inference
AtrainNormDummy = speye(nTrain); % Fallback if Atrain degree isn't saved, or load Atrain from mat file
load(modelFile, 'Atrain'); % Try loading Atrain if saved
if exist('Atrain', 'var')
    trainDegree = full(sum(Atrain, 2));
else
    trainDegree = ones(nTrain, 1);
end

AtestNorm = spdiags(1./sqrt(max(testDegree, 1)), 0, NTest, NTest) ...
    * Atest ...
    * spdiags(1./sqrt(trainDegree), 0, nTrain, nTrain);

%% 5. Run GCN Forward Pass for Inference
% Convert data to dlarray for Deep Learning Toolbox execution

dlXtrain = dlarray(single(Xtrain'));
dlAtest = dlarray(single(full(AtestNorm)));

% Aggregate features using W1, ReLU activation, and W2
Htest = W1 * dlXtrain * dlAtest';
Htest = max(Htest, 0);

Ztest = W2 * Htest;

% Softmax probability calculation
Ztest = Ztest - max(Ztest, [], 1);
Ptest = exp(Ztest);
Ptest = Ptest ./ sum(Ptest, 1);

% Extract predictions back to standard MATLAB arrays
Ptest = extractdata(Ptest)';
[~, predictedClass] = max(Ptest, [], 2);
predictedLabels = predictedClass - 1;

%% 6. Evaluate Performance on Non-Ideal Data

accuracy = mean(predictedLabels == yTest);
fprintf('\n========================================\n');
fprintf('Rx2 Dataset Test Accuracy: %.2f%%\n', accuracy * 100);
fprintf('========================================\n');

% Confusion Matrix
C = confusionmat(yTest, predictedLabels, 'Order', 0:3);
disp('Confusion Matrix (Rows: Actual, Columns: Predicted):');
disp(C);

figure;
confusionchart(C, {'0', '1', '2', '3'});
title(sprintf('Rx2 Data Accuracy: %.2f%%', accuracy * 100));