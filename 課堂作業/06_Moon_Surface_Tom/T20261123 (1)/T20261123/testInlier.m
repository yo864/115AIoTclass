%% 影像特徵點匹配演算法 (CNN Deep Feature Matching - MATLAB R2025b 修正版)
clear; clc; close all;

%% 步驟 1：依序彈出兩次視窗，分別選擇左圖與右圖
[fileName1, pathName1] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.bmp;*.tif', '影像檔案 (*.png, *.jpg, *.jpeg, *.bmp, *.tif)'}, ...
    '【第 1/2 步】請選擇左圖（第一視角影像）');

if isequal(fileName1, 0)
    disp('已取消選擇第一張影像。');
    return;
end
imgPath1 = fullfile(pathName1, fileName1);
fprintf('已讀取左圖：%s\n', imgPath1);
imgLeft = imread(imgPath1);

[fileName2, pathName2] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.bmp;*.tif', '影像檔案 (*.png, *.jpg, *.jpeg, *.bmp, *.tif)'}, ...
    '【第 2/2 步】請選擇右圖（第二視角影像）', ...
    pathName1);

if isequal(fileName2, 0)
    disp('已取消選擇第二張影像。');
    return;
end
imgPath2 = fullfile(pathName2, fileName2);
fprintf('已讀取右圖：%s\n', imgPath2);
imgRight = imread(imgPath2);

% 轉為灰階圖供角點偵測使用
if size(imgLeft, 3) == 3
    grayLeft = rgb2gray(imgLeft);
else
    grayLeft = imgLeft;
end

if size(imgRight, 3) == 3
    grayRight = rgb2gray(imgRight);
else
    grayRight = imgRight;
end

%% 步驟 2：偵測初始特徵點（對應圖中的紅圈與綠圈）
ptsLeft  = detectHarrisFeatures(grayLeft, 'MinQuality', 0.01);
ptsRight = detectHarrisFeatures(grayRight, 'MinQuality', 0.01);

patchRadius = 32;
ptsLeft  = filterBorderPoints(ptsLeft, size(grayLeft), patchRadius);
ptsRight = filterBorderPoints(ptsRight, size(grayRight), patchRadius);

ptsLeft  = ptsLeft.selectStrongest(80);
ptsRight = ptsRight.selectStrongest(80);

%% 步驟 3：建立並初始化 CNN 模型 (LayerGraph -> dlnetwork)
fprintf('正在建立並初始化 ResNet-18 CNN 架構...\n');
rng(42); % 固定隨機種子，確保兩張圖提取的特徵具備一致性
lgraph = resnet18('Weights', 'none');
% 移除末端分類輸出層，再轉換為 dlnetwork 並初始化
lgraph = removeLayers(lgraph, 'ClassificationLayer_predictions');
net = dlnetwork(lgraph);
net = initialize(net);

inputSize = net.Layers(1).InputSize(1:2);
featureLayer = 'pool5';

fprintf('正在透過 CNN 提取特徵向量...\n');
descLeft  = extractCNNDescriptorsR2025b(net, imgLeft, ptsLeft, patchRadius, inputSize, featureLayer);
descRight = extractCNNDescriptorsR2025b(net, imgRight, ptsRight, patchRadius, inputSize, featureLayer);

%% 步驟 4：初始特徵匹配（對應圖中的黃色虛線 - Putative Matches）
indexPairs = matchFeatures(descLeft, descRight, ...
    'MatchThreshold', 60, ...
    'MaxRatio', 0.9, ...
    'Unique', true);

matchedPtsLeft  = ptsLeft(indexPairs(:, 1));
matchedPtsRight = ptsRight(indexPairs(:, 2));

figure('Name', 'Putative Point Matches', 'Color', 'w');
showMatchedFeatures(imgLeft, imgRight, matchedPtsLeft, matchedPtsRight, ...
    'montage', 'PlotOptions', {'ro', 'go', 'y--'});
title('Putative point matches (CNN Deep Features)');

%% 步驟 5：幾何驗證與外點剔除（RANSAC 過濾錯誤連線）
if size(indexPairs, 1) >= 4
    [~, inlierIdx] = estgeotform2d(matchedPtsRight, matchedPtsLeft, 'projective', 'MaxDistance', 5);
    
    inlierPtsLeft  = matchedPtsLeft(inlierIdx);
    inlierPtsRight = matchedPtsRight(inlierIdx);
    
    figure('Name', 'Filtered Inlier Matches', 'Color', 'w');
    showMatchedFeatures(imgLeft, imgRight, inlierPtsLeft, inlierPtsRight, ...
        'montage', 'PlotOptions', {'ro', 'go', 'y--'});
    title(sprintf('Filtered Inlier Matches (保留 %d / %d 組正確配對)', ...
        inlierPtsLeft.Count, matchedPtsLeft.Count));
else
    warning('匹配點數量不足 4 組，無法執行幾何驗證。');
end

%% ==================== 局部輔助函數 ====================

function validPts = filterBorderPoints(pts, imgSize, radius)
    H = imgSize(1);
    W = imgSize(2);
    loc = pts.Location;
    isValid = loc(:,1) > radius & loc(:,1) < (W - radius) & ...
              loc(:,2) > radius & loc(:,2) < (H - radius);
    validPts = pts(isValid);
end

function descriptors = extractCNNDescriptorsR2025b(net, img, pts, radius, inputSize, layerName)
    if size(img, 3) == 1
        img = repmat(img, [1 1 3]);
    end

    numPts = pts.Count;
    patches = zeros([inputSize, 3, numPts], 'single');
    
    for i = 1:numPts
        x = round(pts.Location(i, 1));
        y = round(pts.Location(i, 2));
        patch = img(y-radius+1 : y+radius, x-radius+1 : x+radius, :);
        patches(:, :, :, i) = single(imresize(patch, inputSize));
    end
    
    dlX = dlarray(patches, 'SSCB');
    dlY = predict(net, dlX, 'Outputs', layerName);
    
    rawFeatures = squeeze(extractdata(dlY))';
    if numPts == 1
        rawFeatures = rawFeatures';
    end
    descriptors = normalize(rawFeatures, 2, 'norm');
end
