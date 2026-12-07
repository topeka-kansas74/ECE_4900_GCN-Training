%% Mixed Dataset GCN Training & Evaluation
% This script loads both the ideal and non-ideal datasets, combines them 
% into a single pool, splits them into stratified train/test sets, 
% and trains a robust GCN.

clear;
clc;
close all;

rng(42);

%% 1. Load and Combine Datasets
idealFolder = "/home/kronos/Downloads/GCN_coding/ML_data/ML_data/ideal";
Rx1Folder = "/home/kronos/Downloads/GCN_coding/ML_data/ML_data/rx_data1";
Rx2Folder = "/home/kronos/Downloads/GCN_coding/ML_data/ML_data/rx_data2";

% Create datastores for both folders
imdsIdeal = imageDatastore(idealFolder, IncludeSubfolders=true, LabelSource="foldernames");
imdsRx1Ideal = imageDatastore(Rx1Folder, IncludeSubfolders=true, LabelSource="foldernames");
imdsRx2Ideal = imageDatastore(Rx2Folder, IncludeSubfolders=true, LabelSource="foldernames");

fprintf('Ideal images found: %d\n', numel(imdsIdeal.Files));
fprintf('Non-ideal images found: %d\n', numel(imdsRx1Ideal.Files) + numel(imdsRx2Ideal.Files));

% Merge files and labels into a unified datastore
combinedFiles = [imdsIdeal.Files; imdsRx1Ideal.Files; imdsRx2Ideal.Files];
combinedLabels = [imdsIdeal.Labels; imdsRx1Ideal.Labels; imdsRx2Ideal.Labels];

imds = imageDatastore(combinedFiles);
imds.Labels = combinedLabels;

N = numel(imds.Files);
y = str2double(string(imds.Labels)); % Labels 0, 1, 2, 3

assert(N > 0, 'No images found in the specified folders.');
assert(all(ismember(y, 0:3)), 'Expected folder labels 0, 1, 2, and 3.');

fprintf('Total combined images: %d\n', N);
disp(countEachLabel(imds));

%% 2. Extract and Standardize Features
% Resize each image to 24x24 grayscale, yielding 576 features per node[cite: 1, 2].

imageSize = 24;
numFeatures = imageSize^2;

X = zeros(N, numFeatures);

fprintf('Extracting features from combined dataset...\n');
for i = 1:N
    I = imread(imds.Files{i});

    if isinteger(I)
        I = double(I) / double(intmax(class(I)));
    else
        I = double(I);
    end

    if ndims(I) == 3
        I = 0.2989*I(:,:,1) + 0.5870*I(:,:,2) + 0.1140*I(:,:,3);
    end

    I = imresize(I, [imageSize imageSize]);
    X(i,:) = I(:)';
end

%% 3. Stratified Train/Test Split (80/20)
% Ensures both ideal and non-ideal samples are mixed proportionally 
% into both training and test sets.

trainMask = false(N,1);
testMask = false(N,1);

for c = 0:3
    idx = find(y == c);
    idx = idx(randperm(numel(idx)));

    nTrain = floor(0.8 * numel(idx));

    trainMask(idx(1:nTrain)) = true;
    testMask(idx(nTrain+1:end)) = true;
end

fprintf('Training images: %d\n', sum(trainMask));
fprintf('Test images: %d\n', sum(testMask));

mu = mean(X(trainMask,:), 1);
sigma = std(X(trainMask,:), 0, 1);

sigma(sigma < 1e-8) = 1;

X = (X - mu) ./ sigma;


% One-hot labels: rows are classes, columns are images[cite: 2]
Y = zeros(4, N);
for i = 1:N
    Y(y(i)+1, i) = 1;
end

%% 4. Construct Graph Using Training Images Only
% Build the k-NN graph adjacency matrix using cosine similarity on training data[cite: 2].

k = 8;
Xtrain = X(trainMask, :);
nTrain = size(Xtrain, 1);

trainNorm = sqrt(sum(Xtrain.^2, 2));
trainNorm(trainNorm < 1e-12) = 1;
XtrainNorm = Xtrain ./ trainNorm;

S = XtrainNorm * XtrainNorm';
S(1:nTrain+1:end) = -Inf; % Remove self-loops

Atrain = sparse(nTrain, nTrain);
for i = 1:nTrain
    [~, idx] = sort(S(i, :), 'descend');
    neighbors = idx(1:min(k, nTrain-1));
    Atrain(i, neighbors) = 1;
end

% Symmetrize, add self-loops, and normalize degrees symmetrically[cite: 2]
Atrain = spones(Atrain + Atrain');
Atrain = Atrain + speye(nTrain);

trainDegree = sum(Atrain, 2);
D = spdiags(1./sqrt(trainDegree), 0, nTrain, nTrain);
AtrainNorm = D * Atrain * D;

fprintf('Training graph constructed successfully.\n');

%% 5. Connect Test Images to Training Nodes

Xtest = X(testMask, :);
nTest = size(Xtest, 1);

XtestNorm = Xtest ./ max(sqrt(sum(Xtest.^2, 2)), 1e-12);
Stest = XtestNorm * XtrainNorm';

Atest = sparse(nTest, nTrain);
for i = 1:nTest
    [~, idx] = sort(Stest(i, :), 'descend');
    neighbors = idx(1:min(k, nTrain));
    Atest(i, neighbors) = 1;
end

testDegree = full(sum(Atest, 2));
AtestNorm = spdiags(1./sqrt(max(testDegree, 1)), 0, nTest, nTest) ...
    * Atest ...
    * spdiags(1./sqrt(trainDegree), 0, nTrain, nTrain);

%% 6. Initialize GCN Parameters & Weights

numHidden1 = 128;
numHidden2 = 64;
numHidden3 = 32;

numClasses = 4;

numEpochs = 300;
learnRate = 0.001;
weightDecay = 1e-4;
dropoutRate = 0.1;

dlXtrain = dlarray(single(Xtrain'));
dlAtrain = dlarray(single(full(AtrainNorm)));
dlYtrain = dlarray(single(Y(:, trainMask)));

% He initialization
W1 = dlarray(single(randn(numHidden1, numFeatures) * sqrt(2/numFeatures)));
W2 = dlarray(single(randn(numHidden2, numHidden1) * sqrt(2/numHidden1)));
W3 = dlarray(single(randn(numHidden3, numHidden2) * sqrt(2/numHidden2)));
W4 = dlarray(single(randn(numClasses, numHidden3) * sqrt(2/numHidden3)));

% Adam optimizer states
avgGrad1 = []; avgSqGrad1 = [];
avgGrad2 = []; avgSqGrad2 = [];
avgGrad3 = []; avgSqGrad3 = [];
avgGrad4 = []; avgSqGrad4 = [];

lossHistory = zeros(numEpochs, 1);


%% 7. Train the GCN

fprintf('\nStarting mixed-dataset GCN training...\n');

for epoch = 1:numEpochs

    [loss, gradW1, gradW2, gradW3, gradW4] = ...
        dlfeval(@gcnModelLoss, ...
        W1, W2, W3, W4, ...
        dlXtrain, dlAtrain, dlYtrain, ...
        weightDecay, dropoutRate);

    % Update weights
    [W1, avgGrad1, avgSqGrad1] = ...
        adamupdate(W1, gradW1, avgGrad1, avgSqGrad1, epoch, learnRate);

    [W2, avgGrad2, avgSqGrad2] = ...
        adamupdate(W2, gradW2, avgGrad2, avgSqGrad2, epoch, learnRate);

    [W3, avgGrad3, avgSqGrad3] = ...
        adamupdate(W3, gradW3, avgGrad3, avgSqGrad3, epoch, learnRate);

    [W4, avgGrad4, avgSqGrad4] = ...
        adamupdate(W4, gradW4, avgGrad4, avgSqGrad4, epoch, learnRate);

    lossHistory(epoch) = double(extractdata(loss));

    if mod(epoch, 25) == 0
        fprintf('Epoch %d/%d | Loss: %.6f\n', ...
            epoch, numEpochs, lossHistory(epoch));
    end
end

fprintf('Training complete.\n');

%% 8. Evaluate on the Mixed Test Set

dlAtest = dlarray(single(full(AtestNorm)));

% Layer 1
H1 = W1 * dlXtrain;
H1 = H1 * dlAtrain';
H1 = max(H1, 0);

% Layer 2
H2 = W2 * H1;
H2 = H2 * dlAtrain';
H2 = max(H2, 0);

% Layer 3
H3 = W3 * H2;
H3 = H3 * dlAtrain';
H3 = max(H3, 0);

% Connect test nodes to training nodes
Htest = H3 * dlAtest';

% Output layer
Ztest = W4 * Htest;

% Softmax
Ztest = Ztest - max(Ztest, [], 1);

Ptest = exp(Ztest);
Ptest = Ptest ./ sum(Ptest, 1);

Ptest = extractdata(Ptest)';

[~, predictedClass] = max(Ptest, [], 2);

predictedLabels = predictedClass - 1;
actualLabels = y(testMask);

accuracy = mean(predictedLabels == actualLabels);

%% Confusion Matrix Visualization[cite: 2]

C = confusionmat(actualLabels, predictedLabels, 'Order', 0:3);
disp('Confusion Matrix (Rows: Actual, Columns: Predicted):');
disp(C);

figure;
confusionchart(C, {'0', '1', '2', '3'});
title(sprintf('Full Mixed GCN Test Accuracy: %.2f%%', accuracy * 100));

%% Loss Function Helper[cite: 2]
   function [loss, gradW1, gradW2, gradW3, gradW4] = ...
    gcnModelLoss(W1, W2, W3, W4, X, A, Y, weightDecay, dropoutRate)

    % Layer 1
    H1 = W1 * X;
    H1 = H1 * A';
    H1 = max(H1, 0);

    % Dropout
    H1 = customDropout(H1, dropoutRate);

    % Layer 2
    H2 = W2 * H1;
    H2 = H2 * A';
    H2 = max(H2, 0);

    % Dropout
    H2 = customDropout(H2, dropoutRate);

    % Layer 3
    H3 = W3 * H2;
    H3 = H3 * A';
    H3 = max(H3, 0);

    % Output layer
    Z = W4 * H3;
    Z = Z * A';

    % Softmax
    Z = Z - max(Z, [], 1);

    P = exp(Z);
    P = P ./ sum(P, 1);

    % Cross entropy loss
    loss = -mean(sum(Y .* log(P + 1e-7), 1));

    % L2 regularization
    loss = loss + weightDecay * ...
        (sum(W1.^2, 'all') + ...
         sum(W2.^2, 'all') + ...
         sum(W3.^2, 'all') + ...
         sum(W4.^2, 'all')) / 2;

    % Gradients
    [gradW1, gradW2, gradW3, gradW4] = ...
        dlgradient(loss, W1, W2, W3, W4);

   end

   function X = customDropout(X, dropoutRate)

    if dropoutRate <= 0
        return;
    end

    % Generate random binary mask
    mask = rand(size(X), 'like', extractdata(X)) > dropoutRate;

    % Inverted dropout
    X = X .* dlarray(single(mask)) ./ (1 - dropoutRate);

end

 
