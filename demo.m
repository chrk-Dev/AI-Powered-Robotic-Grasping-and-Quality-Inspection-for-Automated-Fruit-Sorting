

% 1. Check  model exists
if ~exist('svmModel', 'var')
    error('Error: "svmModel" not found. Please run the training script first!');
end

% 2. Open File Selector
[file, path] = uigetfile({'*.jpg;*.png;*.jpeg;*.bmp', 'Image Files'}, 'Select a Fruit Image');
if isequal(file, 0)
    disp('User canceled image selection.');
    return;
end

% 3. Load and Display Image
img = imread(fullfile(path, file));
figure;
imshow(img);
title('Analyzing...', 'Color', 'b');
drawnow;

% 4. Preprocess & Extract Features
% (We must perform the EXACT same math as the training step)
imgResized = imresize(img, [128 128]); 

% A. Extract Color
RedMean = mean(mean(imgResized(:,:,1)));
GreenMean = mean(mean(imgResized(:,:,2)));
BlueMean = mean(mean(imgResized(:,:,3)));

% B. Extract Texture
if size(imgResized, 3) == 3
    grayImg = rgb2gray(imgResized);
else
    grayImg = imgResized;
end

% Use Gray-Level Co-occurrence Matrix (GLCM)
glcm = graycomatrix(grayImg, 'Offset', [0 1], 'Symmetric', true);
stats = graycoprops(glcm, {'Contrast', 'Energy'});

% Create a table for the predictor
singleFeature = table(RedMean, GreenMean, BlueMean, stats.Contrast, stats.Energy, ...
    'VariableNames', {'RedMean', 'GreenMean', 'BlueMean', 'Contrast', 'Energy'});

% 5. Predict using the SVM Model
[prediction, score] = predict(svmModel, singleFeature);

% 6. Show Result
resultText = string(prediction);
confidence = max(score); 

if strcmpi(resultText, 'good')
    title({['DETECTED: ' char(upper(resultText))], ...
           ['Confidence: ' num2str(confidence, '%.2f')]}, ...
           'Color', [0 0.6 0], 'FontSize', 16, 'FontWeight', 'bold');
else
    title({['DETECTED: ' char(upper(resultText))], ...
           ['Confidence: ' num2str(confidence, '%.2f')]}, ...
           'Color', [0.8 0 0], 'FontSize', 16, 'FontWeight', 'bold');
end

disp(['Result: ' char(resultText)]);