% CNN 各階段特徵視覺化
% 需要 Deep Learning Toolbox、Image Processing Toolbox

clear; clc; close all;
rng(0);

%% 1. 讀取輸入影像
% 使用 MATLAB 內建甜椒影像
% 使用自己的圖片時，將 peppers.png 換成圖片檔名
I = imread('peppers.png');

% 灰階影像轉為三通道
if size(I, 3) == 1
    I = repmat(I, [1 1 3]);
end

I = im2single(imresize(I, [224 224]));

figure('Name', '原始輸入影像', 'NumberTitle', 'off');
imshow(I);
title('輸入影像：224 × 224 × 3');

%% 2. 建立示範 CNN
% dlnetwork 不加入 classificationLayer
layers = [
    imageInputLayer([224 224 3], ...
        'Normalization', 'none', 'Name', 'input')

    convolution2dLayer(3, 8, ...
        'Padding', 'same', 'Name', 'conv_shallow')
    reluLayer('Name', 'relu_shallow')
    maxPooling2dLayer(2, ...
        'Stride', 2, 'Name', 'pool_shallow')

    convolution2dLayer(3, 16, ...
        'Padding', 'same', 'Name', 'conv_deep')
    reluLayer('Name', 'relu_deep')
    maxPooling2dLayer(2, ...
        'Stride', 2, 'Name', 'pool_deep')

    fullyConnectedLayer(4, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
];

net = dlnetwork(layerGraph(layers));

%% 3. 前向傳播，取得各階段輸出
% S：空間維度，C：通道，B：批次
dlI = dlarray(reshape(I, [224 224 3 1]), 'SSCB');

[out1, outPool1, out2, outPool2, outProb] = ...
    forward(net, dlI, 'Outputs', ...
    {'relu_shallow', 'pool_shallow', ...
     'relu_deep', 'pool_deep', 'softmax'});

feat1 = extractdata(out1);
pool1 = extractdata(outPool1);
feat2 = extractdata(out2);
pool2 = extractdata(outPool2);
prob = extractdata(outProb);
prob = prob(:);

%% 4. 第一層卷積與 ReLU 的特徵圖
figure('Name', '第一層特徵圖', 'NumberTitle', 'off');

for k = 1:8
    subplot(2, 4, k);
    imshow(mat2gray(feat1(:,:,k)));
    title(sprintf('通道 %d', k));
end

sgtitle('第一層卷積 + ReLU：224 × 224 × 8');

%% 5. 第二層卷積與 ReLU 的特徵圖
figure('Name', '第二層特徵圖', 'NumberTitle', 'off');

for k = 1:16
    subplot(4, 4, k);
    imshow(mat2gray(feat2(:,:,k)));
    title(sprintf('通道 %d', k));
end

sgtitle('第二層卷積 + ReLU：112 × 112 × 16');

%% 6. 池化前後比較
% 自動選擇反應最強的通道，避免選到全黑的通道
strength1 = reshape(sum(sum(feat1, 1), 2), [], 1);
strength2 = reshape(sum(sum(feat2, 1), 2), [], 1);

[~, channel1] = max(strength1);
[~, channel2] = max(strength2);

% 每組使用相同灰階範圍，方便比較
range1 = [0, max(max(feat1(:,:,channel1)))];
range2 = [0, max(max(feat2(:,:,channel2)))];

if range1(2) <= 0
    range1(2) = 1;
end

if range2(2) <= 0
    range2(2) = 1;
end

figure('Name', '池化前後比較', 'NumberTitle', 'off');

subplot(2, 2, 1);
imshow(feat1(:,:,channel1), range1);
title(sprintf('通道 %d：池化前 224 × 224', channel1));

subplot(2, 2, 2);
imshow(pool1(:,:,channel1), range1);
title(sprintf('通道 %d：池化後 112 × 112', channel1));

subplot(2, 2, 3);
imshow(feat2(:,:,channel2), range2);
title(sprintf('通道 %d：池化前 112 × 112', channel2));

subplot(2, 2, 4);
imshow(pool2(:,:,channel2), range2);
title(sprintf('通道 %d：池化後 56 × 56', channel2));

sgtitle('最大池化：每個 2 × 2 區域取最大值');

%% 7. Softmax 示範分數
% 名稱只是示範標籤，網路尚未學會這四個類別
classNames = {'Flower', 'Cup', 'Car', 'Tree'};

figure('Name', 'Softmax 示範分數', 'NumberTitle', 'off');
barh(prob);

set(gca, 'YTick', 1:4, 'YTickLabel', classNames);
xlabel('Softmax 分數');
title('未訓練網路：輸出分數僅供示範');
xlim([0 1]);
grid on;

%% 8. 列出各階段尺寸
Stage = {
    'Input'
    'Conv1 + ReLU'
    'Pool1'
    'Conv2 + ReLU'
    'Pool2'
    'Fully connected'
    'Softmax'
};

OutputSize = {
    '224 x 224 x 3'
    '224 x 224 x 8'
    '112 x 112 x 8'
    '112 x 112 x 16'
    '56 x 56 x 16'
    '4'
    '4'
};

disp(table(Stage, OutputSize));

fprintf('\nSoftmax 分數總和：%.6f\n', sum(prob));
fprintf('注意：本網路尚未訓練，不能用來判斷真實類別。\n');
fprintf('特徵圖使用個別灰階縮放，亮度不可跨通道直接比較。\n');
%本實驗觀察影像經過 CNN 卷積、ReLU 與最大池化後的特徵變化。兩次池化使空間尺寸由 224 × 224 縮小至 112 × 112，再縮小至 56 × 56。部分通道呈現黑色，表示該通道在 ReLU 後的反應為零或較弱。網路尚未訓練，因此 Softmax 分數僅供流程示範，不代表實際分類結果。