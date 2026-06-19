clc;
clear;
close all;

rng(1);

%% Load Dataset

data = readtable('/Users/arun/Desktop/Soman Sir Notes/CFNN/winequality-white.csv', ...
    'Delimiter',';', ...
    'VariableNamingRule','preserve');

%% Display Column Names

disp(data.Properties.VariableNames')

%% Input Features (11)

X = table2array(data(:,1:11));

%% Target Column

Yraw = data.quality;

%% Convert Quality Labels to 0...(N-1)

classes = unique(Yraw);

Y = zeros(size(Yraw));

for i = 1:length(classes)
    Y(Yraw == classes(i)) = i-1;
end

%% Min-Max Normalization

xmin = min(X);
xmax = max(X);

X = (X - xmin) ./ (xmax - xmin);

%% One Hot Encoding

YOH = full(ind2vec(Y'+1))';

%% Train Test Split (80-20)

cv = cvpartition(Y,'HoldOut',0.2);

XTrain = X(training(cv),:);
YTrain = YOH(training(cv),:);

XTest = X(test(cv),:);
YTest = Y(test(cv));

fprintf('\n');
fprintf('=========================================\n');
fprintf('DATASET INFORMATION\n');
fprintf('=========================================\n');

fprintf('Training Samples : %d\n',size(XTrain,1));
fprintf('Testing Samples  : %d\n',size(XTest,1));
fprintf('Features         : %d\n',size(XTrain,2));
fprintf('Classes          : %d\n',size(YTrain,2));

%% ==================================================
%% SINGLE HIDDEN LAYER
%% ==================================================

fprintf('\n');
fprintf('=========================================\n');
fprintf(' SINGLE HIDDEN LAYER PSEUDOINVERSE\n');
fprintf('=========================================\n');

neurons = [50 100 150 200];

for hidden = neurons

    %% Random Matrices

    Q1 = randn(size(XTrain,2),hidden);
    U1 = randn(size(YTrain,2),hidden);

    %% Hidden Target

    Z1_tilde = tanh(XTrain*Q1) + tanh(YTrain*U1);

    %% Hidden Weight

    W1 = pinv(XTrain)*Z1_tilde;

    %% Hidden Output

    Z1 = tanh(XTrain*W1);

    %% Output Weight

    W0 = pinv(Z1)*YTrain;

    %% Train Accuracy

    YPredTrain = Z1*W0;

    [~,trainClass] = max(YPredTrain,[],2);
    trainClass = trainClass - 1;

    trainAcc = mean(trainClass == Y(training(cv)))*100;

    %% Test Accuracy

    Z1Test = tanh(XTest*W1);

    YPredTest = Z1Test*W0;

    [~,testClass] = max(YPredTest,[],2);
    testClass = testClass - 1;

    testAcc = mean(testClass == YTest)*100;

    fprintf('Neurons = %3d | Train = %6.2f%% | Test = %6.2f%%\n',...
        hidden,trainAcc,testAcc);

end

fprintf('=========================================\n');

%% ==================================================
%% TWO HIDDEN LAYERS
%% ==================================================

fprintf('\n');
fprintf('=========================================\n');
fprintf(' TWO HIDDEN LAYER PSEUDOINVERSE\n');
fprintf('=========================================\n');

architectures = {
    [50 50]
    [100 50]
    [100 100]
    [150 100]
    [200 100]
};

bestAcc = 0;

for k = 1:length(architectures)

    arch = architectures{k};

    h1 = arch(1);
    h2 = arch(2);

    %% Layer 1

    Q1 = randn(size(XTrain,2),h1);
    U1 = randn(size(YTrain,2),h1);

    Z1_tilde = tanh(XTrain*Q1) + tanh(YTrain*U1);

    W1 = pinv(XTrain)*Z1_tilde;

    Z1 = tanh(XTrain*W1);

    %% Layer 2

    Q2 = randn(h1,h2);
    U2 = randn(size(YTrain,2),h2);

    Z2_tilde = tanh(Z1*Q2) + tanh(YTrain*U2);

    W2 = pinv(Z1)*Z2_tilde;

    Z2 = tanh(Z1*W2);

    %% Output Layer

    W0 = pinv(Z2)*YTrain;

    %% Training

    YPredTrain = Z2*W0;

    [~,trainClass] = max(YPredTrain,[],2);
    trainClass = trainClass - 1;

    trainAcc = mean(trainClass == Y(training(cv)))*100;

    %% Testing

    Z1Test = tanh(XTest*W1);

    Z2Test = tanh(Z1Test*W2);

    YPredTest = Z2Test*W0;

    [~,testClass] = max(YPredTest,[],2);
    testClass = testClass - 1;

    testAcc = mean(testClass == YTest)*100;

    fprintf('Architecture = [%d %d] | Train = %6.2f%% | Test = %6.2f%%\n',...
        h1,h2,trainAcc,testAcc);

    if testAcc > bestAcc

        bestAcc = testAcc;

        bestW1 = W1;
        bestW2 = W2;
        bestW0 = W0;

    end

end

fprintf('=========================================\n');

%% ==================================================
%% FINAL MODEL
%% ==================================================

Z1Test = tanh(XTest*bestW1);

Z2Test = tanh(Z1Test*bestW2);

YPred = Z2Test*bestW0;

[~,predClass] = max(YPred,[],2);
predClass = predClass - 1;

accuracy = mean(predClass == YTest)*100;

fprintf('\n');
fprintf('Final Test Accuracy = %.2f%%\n',accuracy);

%% Confusion Matrix

cm = confusionmat(YTest,predClass);

figure;
confusionchart(cm);

title('Wine Quality Confusion Matrix');

%% Macro Precision Recall F1

numClasses = size(cm,1);

precision = zeros(numClasses,1);
recall    = zeros(numClasses,1);
f1        = zeros(numClasses,1);

for i = 1:numClasses

    TP = cm(i,i);

    FP = sum(cm(:,i)) - TP;

    FN = sum(cm(i,:)) - TP;

    precision(i) = TP/(TP+FP+eps);

    recall(i) = TP/(TP+FN+eps);

    f1(i) = 2*precision(i)*recall(i) / ...
        (precision(i)+recall(i)+eps);

end

fprintf('\n');
fprintf('Macro Precision = %.4f\n',mean(precision));
fprintf('Macro Recall    = %.4f\n',mean(recall));
fprintf('Macro F1 Score  = %.4f\n',mean(f1));

%% Dimension Check

disp(' ');
disp('Dimension Check');

size(XTrain)
size(Q1)
size(U1)
size(Z1_tilde)
size(W1)
size(Z1)
size(W0)