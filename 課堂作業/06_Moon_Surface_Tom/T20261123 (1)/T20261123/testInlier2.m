%% CNN 深度特徵匹配與對極幾何 (Inliers & Epipolar Lines) 五步驟演算法
clear; clc; close all;

%% 步驟 1：依序彈出兩次視窗，分別選擇左圖與右圖
[fileName1, pathName1] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.bmp;*.tif', '影像檔案 (*.png, *.jpg, *.jpeg, *.bmp, *.tif)'}, ...
    '【第 1/2 步】請選擇第一視角影像（左圖）');
if isequal(fileName1, 0), disp('已取消選擇第一張影像。'); return; end
imgLeft = imread(fullfile(pathName1, fileName1));

[fileName2, pathName2] = uigetfile( ...
    {'*.png;*.jpg;*.jpeg;*.bmp;*.tif', '影像檔案 (*.png, *.jpg, *.jpeg, *.bmp, *.tif)'}, ...
    '【第 2/2 步】請選擇第二視角影像（右圖）', pathName1);
if isequal(fileName2, 0), disp('已取消選擇第二張影像。'); return; end
imgRight = imread(fullfile(pathName2, fileName2));

grayLeft  = im2grayCompat(imgLeft);
grayRight = im2grayCompat(imgRight);

%% 步驟 2：偵測初始特徵點（紅圈與綠圈）
ptsLeft  = detectHarrisFeatures(grayLeft, 'MinQuality', 0.01);
ptsRight = detectHarrisFeatures(grayRight, 'MinQuality', 0.01);

patchRadius = 32;
ptsLeft  = filterBorderPoints(ptsLeft, size(grayLeft), patchRadius);
ptsRight = filterBorderPoints(ptsRight, size(grayRight), patchRadius);

ptsLeft  = ptsLeft.selectStrongest(100);
ptsRight = ptsRight.selectStrongest(100);

%% 步驟 3：建立並初始化 CNN 模型 (ResNet-18) 並提取深度特徵描述子
fprintf('正在建立並初始化 ResNet-18 CNN 架構...\n');
rng(42);
lgraph = resnet18('Weights', 'none');
lgraph = removeLayers(lgraph, 'ClassificationLayer_predictions');
net = dlnetwork(lgraph);
net = initialize(net);

inputSize = net.Layers(1).InputSize(1:2);
featureLayer = 'pool5';

fprintf('正在透過 CNN 提取特徵向量...\n');
descLeft  = extractCNNDescriptorsR2025b(net, imgLeft, ptsLeft, patchRadius, inputSize, featureLayer);
descRight = extractCNNDescriptorsR2025b(net, imgRight, ptsRight, patchRadius, inputSize, featureLayer);

%% 步驟 4：初始特徵匹配（Putative Matches）
indexPairs = matchFeatures(descLeft, descRight, ...
    'MatchThreshold', 65, ...
    'MaxRatio', 0.9, ...
    'Unique', true);

matchedPtsLeft  = ptsLeft(indexPairs(:, 1));
matchedPtsRight = ptsRight(indexPairs(:, 2));

%% 步驟 5：估計基礎矩陣 (Fundamental Matrix) 並計算對極線 (Epipolar Lines)
hasEpipolar = false;
if size(indexPairs, 1) >= 8
    % 使用 RANSAC 估計基礎矩陣 F 並篩選出幾何一致的內點 (Inliers)
    [fMatrix, inlierIdx] = estimateFundamentalMatrix( ...
        matchedPtsLeft, matchedPtsRight, ...
        'Method', 'RANSAC', 'NumTrials', 2000, 'DistanceThreshold', 1.5);
    
    inlierPtsLeft  = matchedPtsLeft(inlierIdx);
    inlierPtsRight = matchedPtsRight(inlierIdx);
    
    if inlierPtsLeft.Count >= 4
        % 計算右圖內點投影在左圖上的對極線方程式 (Ax + By + C = 0)
        epiLines = epipolarLine(fMatrix', inlierPtsRight.Location);
        % 計算對極線與左圖影像邊界的交點座標，供繪圖使用
        linePoints = lineToBorderPoints(epiLines, size(imgLeft));
        hasEpipolar = true;
    end
else
    warning('初步匹配點數量不足 8 組，無法估計基礎矩陣。');
end

%% ==================== 單一畫面整合視覺化 (2x6 網格排版) ====================
fig = figure('Name', 'CNN 特徵匹配與對極幾何 (Epipolar Lines) 五步驟流程', ...
    'Color', 'w', 'Units', 'normalized', 'Position', [0.04 0.08 0.92 0.82]);
t = tiledlayout(2, 6, 'TileSpacing', 'compact', 'Padding', 'compact');
title(t, '基於 CNN (ResNet-18) 與對極幾何之五步驟視覺化流程', 'FontSize', 15, 'FontWeight', 'bold');

% 【子圖 1：步驟 1】原始雙視角影像 (佔 2 格寬)
nexttile(1, [1 2]);
imshowpair(imgLeft, imgRight, 'montage');
title('步驟 1：雙視角影像輸入', 'FontSize', 11, 'FontWeight', 'bold');

% 【子圖 2：步驟 2】CNN 特徵描述子數位指紋 (佔 2 格寬)
nexttile(3, [1 2]);
imagesc(descLeft);
colormap(parula); colorbar;
xlabel('CNN 特徵維度 (pool5: 1 ~ 512 維)');
ylabel('特徵點編號');
title('步驟 2 & 3：角點偵測與 CNN 數位指紋', 'FontSize', 11, 'FontWeight', 'bold');

% 【子圖 3：步驟 4】初始特徵匹配 Putative Matches (佔 2 格寬)
nexttile(5, [1 2]);
showMatchedFeatures(imgLeft, imgRight, matchedPtsLeft, matchedPtsRight, ...
    'montage', 'PlotOptions', {'ro', 'go', 'y--'});
title(sprintf('步驟 4：初始特徵匹配（共 %d 組）', matchedPtsLeft.Count), ...
    'FontSize', 11, 'FontWeight', 'bold');

% 【子圖 4：步驟 5-A】對應上傳圖片左半部：Inliers in First Image (佔 3 格寬)
nexttile(7, [1 3]);
imshow(imgLeft); hold on;
if hasEpipolar
    plot(inlierPtsLeft.Location(:,1), inlierPtsLeft.Location(:,2), ...
        'go', 'MarkerSize', 8, 'LineWidth', 1.8);
    title(sprintf('步驟 5-A：Inliers in First Image（保留 %d 組內點）', inlierPtsLeft.Count), ...
        'FontSize', 12, 'FontWeight', 'bold');
else
    title('步驟 5-A：內點數量不足', 'FontSize', 12, 'Color', 'r');
end
hold off;

% 【子圖 5：步驟 5-B】對應上傳圖片右半部：Inliers and Epipolar Lines (佔 3 格寬)
nexttile(10, [1 3]);
imshow(imgLeft); hold on;
if hasEpipolar
    % 繪製綠圈內點
    plot(inlierPtsLeft.Location(:,1), inlierPtsLeft.Location(:,2), ...
        'go', 'MarkerSize', 8, 'LineWidth', 1.8);
    % 繪製彩色對極線 (交會於對極點 Epipole)
    line(linePoints(:, [1, 3])', linePoints(:, [2, 4])', 'LineWidth', 1.5);
    title('步驟 5-B：Inliers and Epipolar Lines in First Image', ...
        'FontSize', 12, 'FontWeight', 'bold');
else
    title('步驟 5-B：無法繪製對極線', 'FontSize', 12, 'Color', 'r');
end
hold off;

%% ==================== 局部輔助函數 ====================

function grayImg = im2grayCompat(img)
    if size(img, 3) == 3
        grayImg = rgb2gray(img);
    else
        grayImg = img;
    end
end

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
