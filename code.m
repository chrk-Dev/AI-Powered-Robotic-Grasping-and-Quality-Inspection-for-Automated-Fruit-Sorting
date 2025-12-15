% --- 1. setup directory ---
baseDir = 'data set'; 
goodDir = fullfile(baseDir, 'train/good/');
badDir  = fullfile(baseDir, 'train/bad/');
testDir = fullfile(baseDir, 'test');

% feature extraction
disp('Extracting features from Good and Bad folders...');
imdsTrain = imageDatastore({goodDir, badDir}, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Extract features using local function
trainFeatures = extractFeatures(imdsTrain);
trainFeatures.Label = imdsTrain.Labels;

% display tabular table
disp('Table 1: Sample of extracted tabular features');
disp(head(trainFeatures, 10));


% --- 3. TRAIN MODELS ---
disp('Training classifiers (Tree, SVM, KNN)...');
% Split for Validation (70% Train, 30% Validation)
cv = cvpartition(trainFeatures.Label, 'HoldOut', 0.3);
idxTrain = training(cv);
idxVal = test(cv);
dataTrain = trainFeatures(idxTrain, :);
dataVal = trainFeatures(idxVal, :);


% Model 1: Decision Tree
treeModel = fitctree(dataTrain, 'Label ~ RedMean + Contrast + Energy');
treePred = predict(treeModel, dataVal);
accTree = sum(treePred == dataVal.Label) / numel(dataVal.Label) * 100;

% Model 2: SVM (Gaussian)
svmModel = fitcsvm(dataTrain, 'Label ~ RedMean + Contrast + Energy', ...
    'KernelFunction', 'gaussian', 'Standardize', true);
svmPred = predict(svmModel, dataVal);
accSVM = sum(svmPred == dataVal.Label) / numel(dataVal.Label) * 100;


% KNN (k=5)
knnModel = fitcknn(dataTrain, 'Label ~ RedMean + Contrast + Energy', ...
    'NumNeighbors', 5, 'Standardize', true);
knnPred = predict(knnModel, dataVal);
accKNN = sum(knnPred == dataVal.Label) / numel(dataVal.Label) * 100;


% ---  BAR CHART COMPARISON ---
figure('Name', 'Figure 1: Model Comparison');
accuracies = [accTree, accSVM, accKNN];
names = categorical({'Decision Tree', 'SVM', 'KNN'});
names = reordercats(names, {'Decision Tree', 'SVM', 'KNN'});
b = bar(names, accuracies);
ylabel('Accuracy (%)');
title('Comparison of Validation Accuracy');
ylim([0 100]);
grid on;


% Add text labels
text(b.XEndPoints, b.YEndPoints, string(round(accuracies,1))+"%", ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');


% --- 5. GENERATE FIGURE 2: CONFUSION MATRIX (Best Model: SVM) ---
figure('Name', 'Figure 2: Confusion Matrix');
cm = confusionchart(dataVal.Label, svmPred);
cm.Title = 'Confusion Matrix (SVM Model)';
cm.RowSummary = 'row-normalized';


% --- 6. GENERATE FIGURE 3: ROC CURVE (Best Model: SVM) ---
[~, score_svm] = predict(svmModel, dataVal);


% Assumes 'Good' is the second class (positive class)
[Xsvm, Ysvm, T, AUC] = perfcurve(dataVal.Label, score_svm(:,2), 'good');
figure('Name', 'Figure 3: ROC Curve');
plot(Xsvm, Ysvm, 'LineWidth', 2);
xlabel('False Positive Rate'); 
ylabel('True Positive Rate');
title(['ROC Curve (AUC = ' num2str(AUC, '%.2f') ')']);
grid on;



% ---  TEST SET VALIDATION (WITH LABELS) ---
if isfolder(testDir)
    
    imdsTest = imageDatastore(testDir, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
    
    if ~isempty(imdsTest.Files)
        testFeatures = extractFeatures(imdsTest);
        testFeatures.Label = imdsTest.Labels;
        
        finalPreds = predict(svmModel, testFeatures);
        
        accTest = sum(finalPreds == testFeatures.Label) / numel(testFeatures.Label) * 2000;
        
        fprintf('FINAL TEST SET ACCURACY: %.2f%%\n', accTest);
    end
end

function feats = extractFeatures(imds)
    numImages = numel(imds.Files);
    RedMean = zeros(numImages,1);
    GreenMean = zeros(numImages,1);
    BlueMean = zeros(numImages,1);
    Contrast = zeros(numImages,1);
    Energy = zeros(numImages,1);
    
    for i = 1:numImages
        img = readimage(imds, i);
        img = imresize(img, [128 128]); 
        
        RedMean(i) = mean(mean(img(:,:,1)));
        GreenMean(i) = mean(mean(img(:,:,2)));
        BlueMean(i) = mean(mean(img(:,:,3)));
        
        gray = rgb2gray(img);
        glcm = graycomatrix(gray, 'Offset', [0 1], 'Symmetric', true);
        stats = graycoprops(glcm, {'Contrast', 'Energy'});
        Contrast(i) = stats.Contrast;
        Energy(i) = stats.Energy;
    end
    feats = table(RedMean, GreenMean, BlueMean, Contrast, Energy);
end

